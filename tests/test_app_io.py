"""Exercise input/output endpoints with real FAISS and isolated local storage."""

import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import requests
from fastapi.testclient import TestClient

import app
from src.drive_import import DRIVE_FOLDER_URL, DriveImportError, DrivePhoto
from src.search_engine import SearchEngine
from src.thumbnails import render_thumbnail_bytes
from src.vector_store import VectorStore


def photo_bytes(value=100, width=32, height=32):
    ok, encoded = cv2.imencode(".png", np.full((height, width, 3), value, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


class Encoder:
    vector = np.asarray([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

    def encode_image(self, image):
        if not image.any():
            return []
        return [
            {"embedding": self.vector, "bbox": [0, 0, 12, 12]},
            {"embedding": self.vector, "bbox": [12, 12, 24, 24]},
        ]

    def encode_query(self, image):
        if not image.any():
            raise ValueError("no face")
        return self.vector


STORE_URL = "https://photos.example.test"


class StoreResponse:
    def __init__(self, status, chunks=(), read_error=None, headers=None):
        self.status_code = status
        self.headers = headers or {}
        self.chunks = chunks
        self.read_error = read_error
        self.closed = False

    @property
    def content(self):
        raise AssertionError("Store originals must be streamed.")

    def iter_content(self, chunk_size):
        yield from self.chunks
        if self.read_error:
            raise self.read_error

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


class AppIOTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="face-search-test-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.album = self.root / "data" / "event_photos"
        self.album.mkdir(parents=True)
        self.storage = self.root / "storage"
        self.encoder = Encoder()
        self.store = VectorStore(8)
        self.runtime = {
            "encoder": self.encoder,
            "store": self.store,
            "engine": SearchEngine(self.encoder, self.store, similarity_threshold=.23, top_k=1),
        }
        for name, value in (
            ("PROJECT_ROOT", self.root), ("EVENT_PHOTOS_DIR", self.album),
            ("STORAGE_DIR", self.storage), ("_runtime", self.runtime),
        ):
            patcher = patch.object(app, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("PHOTO_STORE_URL", None)
        app._album_photo_keys.cache_clear()
        self.addCleanup(app._album_photo_keys.cache_clear)
        self.client = TestClient(app.app)
        self.addCleanup(self.client.close)

    def import_photos(self, contents):
        photos = [DrivePhoto(str(i), name) for i, (name, _) in enumerate(contents)]
        by_id = {photo.file_id: value for photo, (_, value) in zip(photos, contents)}

        def download(photo, cache=None):
            value = by_id[photo.file_id]
            if isinstance(value, Exception):
                raise value
            return value

        with patch.object(app, "list_drive_photos", return_value=photos):
            with patch.object(app, "download_drive_photo", side_effect=download):
                return self.client.post("/events")

    def indexed_photo(self, name, contents=None):
        path = self.album / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents if contents is not None else photo_bytes())
        self.store.add_face(self.encoder.vector, str(path.relative_to(self.root)), [0, 0, 10, 10])
        return path

    def write_metadata_album(self, *relative_paths):
        self.storage.mkdir(parents=True, exist_ok=True)
        (self.storage / "metadata.json").write_text(
            json.dumps({
                str(i): {"photo_path": f"data/event_photos/{relative}"}
                for i, relative in enumerate(relative_paths)
            }),
            encoding="utf-8",
        )

    def test_import_saves_all_faces_once_and_survives_reload(self):
        with patch.object(self.store, "save", wraps=self.store.save) as save:
            response = self.import_photos([("one.png", photo_bytes(100)), ("two.png", photo_bytes(110))])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["photos_found"], 2)
        self.assertEqual(response.json()["photos_uploaded"], 2)
        self.assertEqual(response.json()["faces_indexed"], 4)
        self.assertEqual(response.json()["source"], DRIVE_FOLDER_URL)
        save.assert_called_once()
        reloaded = VectorStore(8).load(str(self.storage / "faces.faiss"), str(self.storage / "metadata.json"))
        self.assertEqual(len(reloaded), 4)
        self.assertEqual(len(list(self.album.iterdir())), 2)

    def test_reimport_and_content_duplicates_do_not_add_vectors(self):
        data = [("one.png", photo_bytes()), ("renamed.png", photo_bytes())]
        first = self.import_photos(data).json()
        second = self.import_photos(data).json()
        self.assertEqual(first["photos_uploaded"], 1)
        self.assertEqual(first["duplicates_skipped"], 1)
        self.assertEqual(second["photos_uploaded"], 0)
        self.assertEqual(second["duplicates_skipped"], 2)
        self.assertEqual(len(self.store), 2)

    def test_no_faces_corrupt_and_failed_download_do_not_stop_other_photos(self):
        response = self.import_photos([
            ("good.png", photo_bytes()), ("blank.png", photo_bytes(0)),
            ("corrupt.png", b"invalid"), ("unreadable.png", DriveImportError("denied")),
        ])
        data = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["photos_uploaded"], 2)
        self.assertEqual(data["photos_with_no_faces"], 1)
        self.assertEqual(data["faces_indexed"], 2)
        self.assertEqual(len(data["failed_photos"]), 2)
        self.assertEqual(len(list(self.album.iterdir())), 2)
        self.assertFalse(any("corrupt" in p.name for p in self.album.iterdir()))

    def test_reimport_skips_no_face_inference_and_does_not_rewrite_index(self):
        data = [("face.png", photo_bytes()), ("blank.png", photo_bytes(0))]
        self.import_photos(data)
        with patch.object(self.encoder, "encode_image", side_effect=AssertionError("encoded again")):
            with patch.object(self.store, "save", side_effect=AssertionError("saved again")):
                result = self.import_photos(data).json()
        self.assertEqual(result["duplicates_skipped"], 2)
        self.assertEqual(result["failed_photos"], [])

    def test_cached_revision_requires_existing_local_photo_and_index(self):
        def download(photo, cache):
            if cache.get("version") == ["revision"]:
                return None
            cache["version"] = ["revision"]
            return photo_bytes()
        photos = [DrivePhoto("stable-id", "face.png")]
        with patch.object(app, "list_drive_photos", return_value=photos):
            with patch.object(app, "download_drive_photo", side_effect=download):
                self.client.post("/events")
                with patch.object(self.encoder, "encode_image", side_effect=AssertionError("encoded again")):
                    self.assertEqual(self.client.post("/events").json()["duplicates_skipped"], 1)
                # Losing the index must invalidate the remote-revision shortcut.
                self.store.index.reset()
                self.store.metadata.clear()
                result = self.client.post("/events").json()
                self.assertEqual(result["faces_indexed"], 2)
                self.assertEqual(result["failed_photos"], [])

    def test_recovers_a_photo_saved_without_index_metadata(self):
        contents = photo_bytes()
        digest = hashlib.sha256(contents).hexdigest()[:12]
        (self.album / f"previous__{digest}.png").write_bytes(contents)
        data = self.import_photos([("new-name.png", contents)]).json()
        self.assertEqual(data["photos_reindexed"], 1)
        self.assertEqual(data["photos_uploaded"], 0)
        self.assertEqual(len(self.store), 2)

    def test_remote_filename_is_sanitized_for_windows(self):
        response = self.import_photos([('unsafe:<>"?|name.png', photo_bytes())])
        self.assertEqual(response.json()["failed_photos"], [])
        self.assertEqual(len(list(self.album.iterdir())), 1)
        self.assertFalse(any(c in next(self.album.iterdir()).name for c in '<>:"|?*'))

    def test_empty_folder_does_not_require_models(self):
        with patch.object(app, "_load_runtime", side_effect=AssertionError("must not load")):
            response = self.import_photos([])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["photos_found"], 0)
        self.assertIn("message", response.json())

    def test_drive_error_is_reported_and_import_lock_is_released(self):
        with patch.object(app, "list_drive_photos", side_effect=DriveImportError("no access")):
            response = self.client.post("/events")
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.import_photos([]).status_code, 200)

    def test_missing_models_is_reported_without_saving_photos(self):
        with patch.object(app, "_load_runtime", side_effect=FileNotFoundError("model missing")):
            response = self.import_photos([("one.png", photo_bytes())])
        self.assertEqual(response.status_code, 503)
        self.assertEqual(list(self.album.iterdir()), [])

    def test_ready_reports_missing_files_and_lfs_pointers(self):
        models = self.root / "models"
        with patch.object(app, "MODELS_DIR", models):
            missing = self.client.get("/ready")
            self.assertEqual(missing.status_code, 503)
            self.assertIn("storage/faces.faiss", missing.json()["missing"])
            self.assertIn("models/scrfd_10g.onnx", missing.json()["missing"])
            # /health stays a liveness check: the process is up even when the deploy is not ready.
            self.assertEqual(self.client.get("/health").status_code, 200)

            models.mkdir()
            self.storage.mkdir(parents=True, exist_ok=True)
            for path in (
                self.storage / "best_config.json",
                models / "scrfd_10g.onnx",
                models / "arcface_w600k_r50.onnx",
                self.storage / "metadata.json",
            ):
                path.write_bytes(b"{}")
            # A checkout without LFS objects: the index is only a pointer.
            (self.storage / "faces.faiss").write_bytes(
                b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n"
            )
            pointer = self.client.get("/ready")
            self.assertEqual(pointer.status_code, 503)
            self.assertEqual(pointer.json()["missing"], [])
            self.assertEqual(pointer.json()["lfs_pointers"], ["storage/faces.faiss"])

            # A config that exists but cannot be read keeps the deploy not ready (search could not start).
            (self.storage / "faces.faiss").write_bytes(b"\x00real index bytes")
            (self.storage / "best_config.json").write_text("{bad", encoding="utf-8")
            broken = self.client.get("/ready")
            self.assertEqual(broken.status_code, 503)
            self.assertEqual(broken.json()["invalid"], ["storage/best_config.json"])
            (self.storage / "best_config.json").write_bytes(b"{}")

            (self.storage / "faces.faiss").write_bytes(b"\x00real index bytes")
            ready = self.client.get("/ready")
            self.assertEqual(ready.status_code, 200)
            self.assertEqual(ready.json(), {"status": "ready"})

    def test_concurrent_import_is_rejected(self):
        app._import_lock.acquire()
        try:
            self.assertEqual(self.client.post("/events").status_code, 409)
            self.assertEqual(self.client.get("/health").status_code, 200)
        finally:
            app._import_lock.release()

    def test_event_endpoint_has_no_upload_or_source_override(self):
        schema = self.client.get("/openapi.json").json()
        self.assertNotIn("requestBody", schema["paths"]["/events"]["post"])
        with patch.object(app, "list_drive_photos", return_value=[]) as listing:
            response = self.client.post("/events", json={"url": "https://example.com/other"})
        listing.assert_called_once_with()
        self.assertEqual(response.json()["source"], DRIVE_FOLDER_URL)

    def test_search_downloads_all_results_including_more_than_100_photos(self):
        for i in range(121):
            self.indexed_photo(f"photo-{i}.png", photo_bytes(i + 1))
        # Multiple matching faces in one original must still give one download.
        self.store.add_face(self.encoder.vector, str(Path("data") / "event_photos" / "photo-0.png"), [10, 10, 20, 20])
        response = self.client.post("/search", files={"file": ("selfie.png", photo_bytes(), "image/png")})
        data = response.json()
        self.assertEqual(data["count"], 121)
        self.assertEqual(len(self.store), 122)  # Query itself was not indexed.
        matches = data["matches"]
        original = self.root / matches[0]["photo_path"]
        single = self.client.get(matches[0]["download_url"])
        self.assertEqual(single.content, original.read_bytes())
        self.assertIn("attachment", single.headers["content-disposition"])
        zipped = self.client.post("/downloads/zip", json={"photos": [m["photo_path"] for m in matches]})
        self.assertEqual(zipped.status_code, 200)
        self.assertEqual(zipped.headers["content-type"], "application/zip")
        with zipfile.ZipFile(io.BytesIO(zipped.content)) as bundle:
            self.assertEqual(len(bundle.namelist()), 121)
            self.assertIsNone(bundle.testzip())
            for match in matches:
                path = self.root / match["photo_path"]
                self.assertEqual(bundle.read("anh-cua-ban/" + path.name), path.read_bytes())

    def test_search_results_download_the_original_from_the_store(self):
        relative = "team/remote.png"
        self.write_metadata_album(relative)
        self.store.add_face(self.encoder.vector, r"data\event_photos\team\remote.png", [0, 0, 10, 10])
        os.environ["PHOTO_STORE_URL"] = STORE_URL
        response = self.client.post(
            "/search", files={"file": ("selfie.png", photo_bytes(), "image/png")},
        )
        self.assertEqual(response.status_code, 200)
        match = response.json()["matches"][0]
        self.assertEqual(match["photo_url"], "/event-photos/team/remote.png")

        original = photo_bytes(123)
        upstream = StoreResponse(
            200, (original[:20], original[20:]), headers={"Content-Length": str(len(original))},
        )
        with patch.object(requests.Session, "request", return_value=upstream) as get:
            download = self.client.get(match["download_url"])
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.content, original)
        self.assertEqual(download.headers["content-length"], str(len(original)))
        self.assertEqual(download.headers["content-type"], "image/png")
        self.assertEqual(download.headers["content-disposition"], 'attachment; filename="remote.png"')
        self.assertEqual(download.headers["cache-control"], app.PHOTO_CACHE_CONTROL)
        self.assertTrue(upstream.closed)
        self.assertEqual(get.call_args.kwargs["url"], f"{STORE_URL}/originals/team/remote.png")
        self.assertTrue(get.call_args.kwargs["stream"])

    def test_store_download_handles_quoted_and_unicode_attachment_names(self):
        self.write_metadata_album('ảnh "một".jpg')
        os.environ["PHOTO_STORE_URL"] = STORE_URL
        with patch.object(requests.Session, "request", return_value=StoreResponse(200, (b"bytes",))):
            response = self.client.get("/downloads/photo/%E1%BA%A3nh%20%22m%E1%BB%99t%22.jpg")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(
            response.headers["content-disposition"],
            "attachment; filename*=UTF-8''%E1%BA%A3nh%20_m%E1%BB%99t_.jpg",
        )

    def test_store_download_maps_missing_and_unavailable_originals(self):
        self.write_metadata_album("remote.jpg")
        os.environ["PHOTO_STORE_URL"] = STORE_URL
        url = "/downloads/photo/remote.jpg"
        cases = (
            (StoreResponse(404), None, 404),
            (StoreResponse(403), None, 502),
            (StoreResponse(503), None, 502),
            (None, requests.Timeout("connection timed out"), 502),
            (StoreResponse(200, read_error=requests.ConnectionError("read timed out")), None, 502),
        )
        for upstream, error, status in cases:
            with (
                self.subTest(status=status, error=error),
                patch.object(requests.Session, "request", return_value=upstream, side_effect=error),
            ):
                response = self.client.get(url)
                self.assertEqual(response.status_code, status)
                self.assertIn("PHOTO_STORE_URL", response.json()["detail"])
                if upstream is not None:
                    self.assertTrue(upstream.closed)

    def test_zip_streams_store_originals_into_the_archive(self):
        self.write_metadata_album("team/ảnh.png", "remote.jpg")
        os.environ["PHOTO_STORE_URL"] = STORE_URL
        first = StoreResponse(200, (b"first ", b"original"))
        second = StoreResponse(200, (b"second original",))
        photos = ["data/event_photos/team/ảnh.png", "data/event_photos/remote.jpg", "team/ảnh.png"]
        with patch.object(requests.Session, "request", side_effect=[first, second]) as get:
            response = self.client.post("/downloads/zip", json={"photos": photos})
        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            self.assertEqual(archive.namelist(), ["anh-cua-ban/team/ảnh.png", "anh-cua-ban/remote.jpg"])
            self.assertEqual(archive.read("anh-cua-ban/team/ảnh.png"), b"first original")
            self.assertEqual(archive.read("anh-cua-ban/remote.jpg"), b"second original")
        self.assertEqual(
            [call.args[1] for call in get.call_args_list],
            [f"{STORE_URL}/originals/team/%E1%BA%A3nh.png", f"{STORE_URL}/originals/remote.jpg"],
        )
        self.assertTrue(first.closed and second.closed)

    def test_zip_reports_store_errors_before_sending_an_archive(self):
        self.write_metadata_album("remote.jpg")
        os.environ["PHOTO_STORE_URL"] = STORE_URL
        for upstream, status in (
            (StoreResponse(404), 404),
            (StoreResponse(200, (b"partial",), requests.ConnectionError("read timed out")), 502),
        ):
            with (
                self.subTest(status=status),
                patch.object(requests.Session, "request", return_value=upstream),
            ):
                response = self.client.post("/downloads/zip", json={"photos": ["remote.jpg"]})
            self.assertEqual(response.status_code, status)
            self.assertIn("PHOTO_STORE_URL", response.json()["detail"])
            self.assertTrue(upstream.closed)

    def test_blob_search_reuses_search_pipeline_and_deletes_query_blob(self):
        self.indexed_photo("one.png")
        contents = photo_bytes()
        with patch.object(app, "_read_query_blob", return_value=contents) as read_blob:
            with patch.object(app, "_delete_query_blob") as delete_blob:
                response = self.client.post(
                    "/search-blob",
                    json={"pathname": "query/selfie.png", "is_face_crop": False},
                )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)
        read_blob.assert_called_once_with("query/selfie.png")
        delete_blob.assert_called_once_with("query/selfie.png")

    def test_blob_paths_are_restricted_to_query_images(self):
        for pathname in ("photo.png", "query/../photo.png", "query/selfie.txt"):
            with self.subTest(pathname=pathname):
                response = self.client.post("/search-blob", json={"pathname": pathname})
                self.assertEqual(response.status_code, 400)

    def test_event_import_is_read_only_on_vercel(self):
        with patch.dict("os.environ", {"VERCEL": "1"}):
            response = self.client.post("/events")
        self.assertEqual(response.status_code, 501)

    def test_zip_deduplicates_and_preserves_subfolders_unicode_and_names(self):
        first = self.indexed_photo("nhóm một/ảnh.png", photo_bytes(100))
        second = self.indexed_photo("nhóm hai/ảnh.png", photo_bytes(110))
        paths = [str(first.relative_to(self.root)), str(second.relative_to(self.root)), str(first)]
        response = self.client.post("/downloads/zip", json={"photos": paths})
        self.assertEqual(response.status_code, 200)
        with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
            self.assertEqual(set(bundle.namelist()), {"anh-cua-ban/nhóm một/ảnh.png", "anh-cua-ban/nhóm hai/ảnh.png"})

    def test_zip_temporary_file_is_closed_after_response(self):
        path = self.indexed_photo("photo.png")
        archive = tempfile.TemporaryFile()
        with patch.object(app.tempfile, "TemporaryFile", return_value=archive):
            response = self.client.post("/downloads/zip", json={"photos": [str(path)]})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(archive.closed)

    def test_zip_temporary_file_is_closed_on_build_error(self):
        path = self.indexed_photo("photo.png")
        archive = tempfile.TemporaryFile()
        with patch.object(app.tempfile, "TemporaryFile", return_value=archive):
            with patch.object(app.zipfile.ZipFile, "write", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    self.client.post("/downloads/zip", json={"photos": [str(path)]})
        self.assertTrue(archive.closed)

    def test_zip_rejects_missing_and_empty_selection(self):
        self.assertEqual(self.client.post("/downloads/zip", json={"photos": []}).status_code, 422)
        self.assertEqual(self.client.post("/downloads/zip", json={"photos": ["data/event_photos/missing.png"]}).status_code, 404)

    def test_download_cannot_read_outside_album_or_non_images(self):
        (self.root / "secret.png").write_bytes(b"secret")
        (self.album / "notes.txt").write_text("not an image")
        for path, status in (
            ("secret.png", 404),
            ("data/event_photos/../../secret.png", 400),
            ("data/event_photos/notes.txt", 400),
            ("\x00", 400),
        ):
            with self.subTest(path=path):
                response = self.client.post("/downloads/zip", json={"photos": [path]})
                self.assertEqual(response.status_code, status)
        response = self.client.get("/downloads/photo/%2E%2E/%2E%2E/secret.png")
        self.assertEqual(response.status_code, 400)

    def test_search_empty_and_unreadable_selfie(self):
        self.assertEqual(self.client.post("/search", files={"file": ("empty.png", b"", "image/png")}).status_code, 400)
        self.assertEqual(self.client.post("/search", files={"file": ("invalid.png", b"invalid", "image/png")}).status_code, 400)
        self.assertEqual(self.client.post("/search", files={"file": ("blank.png", photo_bytes(0), "image/png")}).status_code, 400)
        response = self.client.post("/search", files={"file": ("selfie.png", photo_bytes(), "image/png")})
        self.assertEqual(response.json()["matches"], [])

    def test_ui_has_fixed_drive_source_selfie_and_both_download_options(self):
        page = self.client.get("/").text
        self.assertIn(DRIVE_FOLDER_URL, page)
        self.assertNotIn('id="event-files"', page)
        self.assertIn('id="query-file"', page)
        self.assertIn("/search-blob", page)
        self.assertIn("/api/blob-upload", page)
        self.assertNotIn("__BLOB_UPLOAD_ENABLED__", page)
        self.assertIn('id="download-all"', page)
        self.assertIn("result.download_url", page)
        self.assertIn("photo-score", page)
        self.assertNotIn("__DRIVE_FOLDER_URL__", page)

    def test_list_photos_empty_album_does_not_load_runtime(self):
        with patch.object(app, "_load_runtime", side_effect=AssertionError("must not load")):
            response = self.client.get("/photos")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "photos": [],
                "total": 0,
                "offset": 0,
                "limit": 60,
                "has_more": False,
            },
        )

    def test_list_photos_newest_first_tie_breaker_pagination_and_excludes_outside_symlinks(self):
        outside = self.root / "outside.jpg"
        outside.write_bytes(photo_bytes(50))

        older = self.album / "older.jpg"
        older.write_bytes(photo_bytes(60))
        tie_b = self.album / "sub" / "b_tie.PNG"
        tie_b.parent.mkdir(parents=True, exist_ok=True)
        tie_b.write_bytes(photo_bytes(70))
        tie_a = self.album / "a_tie.jpg"
        tie_a.write_bytes(photo_bytes(80))
        newest = self.album / "nhóm một" / "newest__abc123.jpeg"
        newest.parent.mkdir(parents=True, exist_ok=True)
        newest.write_bytes(photo_bytes(90))

        # Non-image, outside symlink, and broken symlink must all be skipped.
        (self.album / "notes.txt").write_text("ignore me", encoding="utf-8")
        escape_link = self.album / "escape.jpg"
        escape_link.symlink_to(outside)
        broken_link = self.album / "broken.jpg"
        broken_link.symlink_to(self.album / "does-not-exist.jpg")

        os.utime(older, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
        os.utime(tie_a, ns=(1_700_000_100_000_000_000, 1_700_000_100_000_000_000))
        os.utime(tie_b, ns=(1_700_000_100_000_000_000, 1_700_000_100_000_000_000))
        os.utime(newest, ns=(1_700_000_200_000_000_000, 1_700_000_200_000_000_000))

        with patch.object(app, "_load_runtime", side_effect=AssertionError("must not load")):
            page1 = self.client.get("/photos", params={"offset": 0, "limit": 2})
            page2 = self.client.get("/photos", params={"offset": 2, "limit": 2})
            page3 = self.client.get("/photos", params={"offset": 4, "limit": 2})

        self.assertEqual(page1.status_code, 200)
        data1 = page1.json()
        self.assertEqual(data1["total"], 4)
        self.assertEqual(data1["offset"], 0)
        self.assertEqual(data1["limit"], 2)
        self.assertTrue(data1["has_more"])
        self.assertEqual(
            [item["photo_path"] for item in data1["photos"]],
            [
                "data/event_photos/nhóm một/newest__abc123.jpeg",
                "data/event_photos/a_tie.jpg",
            ],
        )

        first = data1["photos"][0]
        self.assertEqual(first["filename"], "newest__abc123.jpeg")
        self.assertEqual(first["photo_url"], "/event-photos/nh%C3%B3m%20m%E1%BB%99t/newest__abc123.jpeg")
        self.assertEqual(first["thumbnail_url"], "/thumbnails/nh%C3%B3m%20m%E1%BB%99t/newest__abc123.jpeg")
        self.assertEqual(first["download_url"], "/downloads/photo/nh%C3%B3m%20m%E1%BB%99t/newest__abc123.jpeg")
        parsed_ts = datetime.fromisoformat(first["modified_at"])
        self.assertEqual(parsed_ts.tzinfo, timezone.utc)

        data2 = page2.json()
        self.assertEqual(data2["total"], 4)
        self.assertEqual(data2["offset"], 2)
        self.assertEqual(data2["limit"], 2)
        self.assertFalse(data2["has_more"])
        self.assertEqual(
            [item["photo_path"] for item in data2["photos"]],
            [
                "data/event_photos/sub/b_tie.PNG",
                "data/event_photos/older.jpg",
            ],
        )

        data3 = page3.json()
        self.assertEqual(data3["photos"], [])
        self.assertEqual(data3["total"], 4)
        self.assertFalse(data3["has_more"])

    def test_list_photos_query_validation(self):
        self.assertEqual(self.client.get("/photos", params={"offset": -1}).status_code, 422)
        self.assertEqual(self.client.get("/photos", params={"limit": 0}).status_code, 422)
        self.assertEqual(self.client.get("/photos", params={"limit": 201}).status_code, 422)

    def test_search_returns_thumbnail_url_and_matches_list_photos_ids(self):
        self.indexed_photo("event/IMG_001__abc123def456.jpg", photo_bytes(120, width=800, height=400))
        listed = self.client.get("/photos").json()["photos"]
        searched = self.client.post(
            "/search",
            files={"file": ("selfie.png", photo_bytes(), "image/png")},
        )
        self.assertEqual(searched.status_code, 200)
        matches = searched.json()["matches"]
        self.assertEqual(len(matches), 1)
        self.assertEqual(len(listed), 1)
        self.assertEqual(matches[0]["photo_path"], listed[0]["photo_path"])
        self.assertEqual(matches[0]["photo_url"], listed[0]["photo_url"])
        self.assertEqual(matches[0]["thumbnail_url"], listed[0]["thumbnail_url"])
        self.assertEqual(matches[0]["download_url"], listed[0]["download_url"])

        thumb = self.client.get(matches[0]["thumbnail_url"])
        self.assertEqual(thumb.status_code, 200)
        self.assertEqual(thumb.headers["content-type"], "image/jpeg")

    def test_thumbnail_resizes_large_images_and_preserves_small_without_upscaling(self):
        landscape = self.album / "landscape.png"
        landscape.write_bytes(photo_bytes(120, width=1600, height=800))
        portrait = self.album / "portrait.png"
        portrait.write_bytes(photo_bytes(130, width=600, height=1200))
        small = self.album / "small.png"
        small.write_bytes(photo_bytes(140, width=200, height=150))

        with patch.object(app, "_load_runtime", side_effect=AssertionError("must not load")):
            r_land = self.client.get("/thumbnails/landscape.png", params={"w": 400})
            r_port = self.client.get("/thumbnails/portrait.png", params={"w": 400})
            r_small = self.client.get("/thumbnails/small.png", params={"w": 720})

        for resp in (r_land, r_port, r_small):
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.headers["content-type"], "image/jpeg")
            self.assertEqual(resp.headers["cache-control"], app.PHOTO_CACHE_CONTROL)

        img_land = cv2.imdecode(np.frombuffer(r_land.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        img_port = cv2.imdecode(np.frombuffer(r_port.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        img_small = cv2.imdecode(np.frombuffer(r_small.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img_land.shape[:2], (200, 400))
        self.assertEqual(img_port.shape[:2], (400, 200))
        self.assertEqual(img_small.shape[:2], (150, 200))

    def test_thumbnail_disk_cache_hit_and_invalidation_on_file_update(self):
        target = self.album / "cached.png"
        target.write_bytes(photo_bytes(100, width=1000, height=500))

        first = self.client.get("/thumbnails/cached.png", params={"w": 300})
        self.assertEqual(first.status_code, 200)
        cache_dir = self.storage / "thumbnails"
        cached_files = list(cache_dir.glob("*.jpg"))
        self.assertEqual(len(cached_files), 1)

        with patch.object(app.cv2, "imread", side_effect=AssertionError("should hit disk cache")):
            second = self.client.get("/thumbnails/cached.png", params={"w": 300})
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.content, first.content)

        # Updating the source file must invalidate the cache key.
        target.write_bytes(photo_bytes(220, width=500, height=1000))
        new_mtime = target.stat().st_mtime_ns + 1_000_000_000
        os.utime(target, ns=(new_mtime, new_mtime))
        third = self.client.get("/thumbnails/cached.png", params={"w": 300})
        self.assertEqual(third.status_code, 200)
        img_third = cv2.imdecode(np.frombuffer(third.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img_third.shape[:2], (300, 150))
        self.assertEqual(len(list(cache_dir.glob("*.jpg"))), 2)

    def test_store_redirects_select_renditions_and_cache_the_album_lookup(self):
        self.write_metadata_album("team/ảnh #1.png")
        os.environ["PHOTO_STORE_URL"] = STORE_URL
        relative = "team/%E1%BA%A3nh%20%231.png"
        with (
            patch.object(app, "_list_event_photos", wraps=app._list_event_photos) as listing,
            patch.object(requests.Session, "request", side_effect=AssertionError("Unexpected HTTP request")),
        ):
            for width, rendition in ((None, 720), (120, 720), (720, 720), (721, 1600), (1600, 1600)):
                with self.subTest(width=width):
                    query = {} if width is None else {"w": width}
                    response = self.client.get(
                        f"/thumbnails/{relative}", params=query, follow_redirects=False,
                    )
                    self.assertEqual(response.status_code, 302)
                    self.assertEqual(response.headers["location"], f"{STORE_URL}/w{rendition}/{relative}")
                    self.assertEqual(response.headers["cache-control"], app.PHOTO_CACHE_CONTROL)

            original = self.client.get(f"/event-photos/{relative}", follow_redirects=False)
            self.assertEqual(original.status_code, 302)
            self.assertEqual(original.headers["location"], f"{STORE_URL}/originals/{relative}")
            self.assertEqual(original.headers["cache-control"], app.PHOTO_CACHE_CONTROL)
            listing.assert_called_once_with()

    def test_store_serves_only_listed_album_photos(self):
        self.write_metadata_album("listed.png")
        os.environ["PHOTO_STORE_URL"] = STORE_URL
        with patch.object(requests.Session, "request", side_effect=AssertionError("Unexpected HTTP request")):
            for prefix in ("/thumbnails", "/event-photos", "/downloads/photo"):
                response = self.client.get(f"{prefix}/unlisted.png", follow_redirects=False)
                self.assertEqual(response.status_code, 404)
            response = self.client.post("/downloads/zip", json={"photos": ["unlisted.png"]})
            self.assertEqual(response.status_code, 404)
            self.assertEqual(self.client.get("/event-photos/listed.png", follow_redirects=False).status_code, 302)
            self.write_metadata_album("replacement.png")
            self.assertEqual(self.client.get("/event-photos/listed.png", follow_redirects=False).status_code, 404)
            self.assertEqual(self.client.get("/event-photos/replacement.png", follow_redirects=False).status_code, 302)

    def test_store_url_is_required_only_for_listed_remote_photos(self):
        self.write_metadata_album("listed.png")
        for prefix in ("/thumbnails", "/event-photos", "/downloads/photo"):
            with self.subTest(prefix=prefix):
                response = self.client.get(f"{prefix}/listed.png", follow_redirects=False)
                self.assertEqual(response.status_code, 503)
                self.assertIn("PHOTO_STORE_URL", response.json()["detail"])
        response = self.client.post("/downloads/zip", json={"photos": ["listed.png"]})
        self.assertEqual(response.status_code, 503)
        self.assertIn("PHOTO_STORE_URL", response.json()["detail"])

    def test_local_files_take_priority_over_the_store(self):
        original = photo_bytes(123)
        self.indexed_photo("local.png", original)
        os.environ["PHOTO_STORE_URL"] = STORE_URL
        with patch.object(requests.Session, "request", side_effect=AssertionError("Unexpected HTTP request")):
            inline = self.client.get("/event-photos/local.png")
            attachment = self.client.get("/downloads/photo/local.png")
            thumbnail = self.client.get("/thumbnails/local.png")
        self.assertEqual(inline.status_code, 200)
        self.assertEqual(inline.content, original)
        self.assertEqual(attachment.status_code, 200)
        self.assertEqual(attachment.content, original)
        self.assertEqual(attachment.headers["content-disposition"], 'attachment; filename="local.png"')
        self.assertEqual(thumbnail.status_code, 200)
        self.assertEqual(thumbnail.headers["content-type"], "image/jpeg")

    def test_thumbnail_rejects_invalid_missing_traversal_symlink_non_image_and_corrupt(self):
        outside = self.root / "secret.png"
        outside.write_bytes(photo_bytes(50))
        (self.album / "notes.txt").write_text("not an image", encoding="utf-8")
        (self.album / "corrupt.jpg").write_bytes(b"not valid image bytes")
        escape_link = self.album / "escape.png"
        escape_link.symlink_to(outside)

        self.assertEqual(self.client.get("/thumbnails/missing.png").status_code, 404)
        self.assertEqual(self.client.get("/thumbnails/%2E%2E/%2E%2E/secret.png").status_code, 400)
        self.assertEqual(self.client.get("/thumbnails/escape.png").status_code, 400)
        self.assertEqual(self.client.get("/thumbnails/notes.txt").status_code, 400)
        self.assertEqual(self.client.get("/thumbnails/corrupt.jpg").status_code, 422)
        self.assertEqual(self.client.get("/thumbnails/corrupt.jpg", params={"w": 119}).status_code, 422)
        self.assertEqual(self.client.get("/thumbnails/corrupt.jpg", params={"w": 1601}).status_code, 422)

    def test_thumbnail_falls_back_when_storage_dir_is_unwritable(self):
        target = self.album / "fallback.png"
        target.write_bytes(photo_bytes(150, width=900, height=600))

        # Make STORAGE_DIR a regular file so STORAGE_DIR / "thumbnails" cannot be created.
        blocked_storage = self.root / "blocked_storage"
        blocked_storage.write_text("not a dir", encoding="utf-8")
        fallback_tmp = self.root / "tmp_fallback"
        fallback_tmp.mkdir()

        with (
            patch.object(app, "STORAGE_DIR", blocked_storage),
            patch.object(app.tempfile, "gettempdir", return_value=str(fallback_tmp)),
        ):
            first = self.client.get("/thumbnails/fallback.png", params={"w": 300})
            self.assertEqual(first.status_code, 200)
            self.assertEqual(first.headers["content-type"], "image/jpeg")
            fallback_cache = fallback_tmp / "face_search_thumbnails"
            self.assertEqual(len(list(fallback_cache.glob("*.jpg"))), 1)

            with patch.object(app.cv2, "imread", side_effect=AssertionError("should hit fallback cache")):
                second = self.client.get("/thumbnails/fallback.png", params={"w": 300})
            self.assertEqual(second.status_code, 200)
            self.assertEqual(second.content, first.content)

        # Even if both cache directories fail, the request still succeeds cleanly.
        blocked_tmp = self.root / "blocked_tmp"
        blocked_tmp.write_text("not a dir", encoding="utf-8")
        with (
            patch.object(app, "STORAGE_DIR", blocked_storage),
            patch.object(app.tempfile, "gettempdir", return_value=str(blocked_tmp)),
        ):
            third = self.client.get("/thumbnails/fallback.png", params={"w": 300})
            self.assertEqual(third.status_code, 200)
            self.assertEqual(third.headers["content-type"], "image/jpeg")


    def test_list_photos_falls_back_to_metadata_when_album_dir_is_empty(self):
        metadata = {
            "0": {"photo_path": "data/event_photos/DSC0001__aaa111.jpg", "bbox": [0, 0, 10, 10]},
            "1": {"photo_path": "data/event_photos/DSC0001__aaa111.jpg", "bbox": [20, 20, 40, 40]},
            "2": {"photo_path": "data/event_photos/day2/nhóm một/DSC0002__bbb222.JPG", "bbox": [0, 0, 10, 10]},
            "3": {"photo_path": "../secret.jpg", "bbox": [0, 0, 10, 10]},
            "4": {"photo_path": "data/event_photos/notes.txt", "bbox": [0, 0, 10, 10]},
            "5": {"photo_path": "data/event_photos/DSC0003__ccc333.png", "bbox": [0, 0, 10, 10]},
        }
        self.storage.mkdir(parents=True, exist_ok=True)
        (self.storage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False),
            encoding="utf-8",
        )

        with patch.object(app, "_load_runtime", side_effect=AssertionError("must not load")):
            page1 = self.client.get("/photos", params={"offset": 0, "limit": 2})
            page2 = self.client.get("/photos", params={"offset": 2, "limit": 2})
            home = self.client.get("/")

        self.assertEqual(page1.status_code, 200)
        data1 = page1.json()
        self.assertEqual(data1["total"], 3)
        self.assertTrue(data1["has_more"])
        self.assertEqual(
            [item["photo_path"] for item in data1["photos"]],
            [
                "data/event_photos/DSC0003__ccc333.png",
                "data/event_photos/day2/nhóm một/DSC0002__bbb222.JPG",
            ],
        )
        self.assertEqual(
            data1["photos"][1]["photo_url"],
            "/event-photos/day2/nh%C3%B3m%20m%E1%BB%99t/DSC0002__bbb222.JPG",
        )
        self.assertEqual(
            data1["photos"][1]["thumbnail_url"],
            "/thumbnails/day2/nh%C3%B3m%20m%E1%BB%99t/DSC0002__bbb222.JPG",
        )
        self.assertEqual(
            data1["photos"][1]["download_url"],
            "/downloads/photo/day2/nh%C3%B3m%20m%E1%BB%99t/DSC0002__bbb222.JPG",
        )
        parsed_ts = datetime.fromisoformat(data1["photos"][0]["modified_at"])
        self.assertEqual(parsed_ts.tzinfo, timezone.utc)

        data2 = page2.json()
        self.assertEqual(data2["total"], 3)
        self.assertFalse(data2["has_more"])
        self.assertEqual(
            [item["photo_path"] for item in data2["photos"]],
            ["data/event_photos/DSC0001__aaa111.jpg"],
        )

        # Homepage also reflects the indexed count when local disk is empty.
        self.assertEqual(home.status_code, 200)
        self.assertIn('id="album-total">3<', home.text)

    def test_list_photos_supports_wrapped_metadata_and_ignores_corrupt_metadata(self):
        wrapped = {
            "metadata": {
                "0": {"photo_path": "data/event_photos/wrapped.jpg"},
            }
        }
        self.storage.mkdir(parents=True, exist_ok=True)
        meta_file = self.storage / "metadata.json"
        meta_file.write_text(json.dumps(wrapped), encoding="utf-8")
        resp = self.client.get("/photos")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["total"], 1)
        self.assertEqual(resp.json()["photos"][0]["photo_path"], "data/event_photos/wrapped.jpg")

        meta_file.write_text("{not valid json", encoding="utf-8")
        resp_bad = self.client.get("/photos")
        self.assertEqual(resp_bad.status_code, 200)
        self.assertEqual(resp_bad.json()["total"], 0)

    def test_render_thumbnail_bytes_resizes_and_rejects_corrupt_input(self):
        encoded = render_thumbnail_bytes(photo_bytes(110, width=1000, height=500), 400)
        decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[:2], (200, 400))

        small = render_thumbnail_bytes(photo_bytes(110, width=180, height=120), 720)
        decoded_small = cv2.imdecode(np.frombuffer(small, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded_small.shape[:2], (120, 180))

        with self.assertRaises(ValueError):
            render_thumbnail_bytes(b"not-an-image", 400)


if __name__ == "__main__":
    unittest.main()
