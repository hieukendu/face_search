"""Exercise the copy job with fake Drive, R2, and album endpoints."""

import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import cv2
import numpy as np
from botocore.exceptions import ClientError

from scripts import copy_photos_to_store as copy_job
from src.drive_import import DriveImportError, DrivePhoto


R2_ENV = {
    "R2_ACCOUNT_ID": "fake-account",
    "R2_ACCESS_KEY_ID": "fake-access",
    "R2_SECRET_ACCESS_KEY": "fake-secret",
    "R2_BUCKET": "fake-bucket",
}


def s3_error(status, operation):
    return ClientError({
        "ResponseMetadata": {"HTTPStatusCode": status},
        "Error": {"Code": str(status), "Message": R2_ENV["R2_SECRET_ACCESS_KEY"]},
    }, operation)


class FakeS3:
    def __init__(self, keys=()):
        self.keys = set(keys)
        self.heads = []
        self.puts = []
        self.head_error = {}
        self.put_error = {}
        self.closed = False

    def head_object(self, *, Bucket, Key):
        self.heads.append(Key)
        if Key in self.head_error:
            raise self.head_error[Key]
        if Key not in self.keys:
            raise s3_error(404, "HeadObject")

    def put_object(self, **kwargs):
        key = kwargs["Key"]
        if key in self.put_error:
            raise self.put_error[key]
        self.puts.append(kwargs)
        self.keys.add(key)

    def close(self):
        self.closed = True


def photo_bytes(value):
    ok, data = cv2.imencode(".png", np.full((500, 1000, 3), value, dtype=np.uint8))
    assert ok
    return data.tobytes()


class CopyPhotosTest(unittest.TestCase):
    def run_job(self, album, s3, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, R2_ENV, clear=True),
            patch.object(copy_job, "_read_album", return_value=album),
            patch.object(copy_job, "_create_s3", return_value=s3) as create_s3,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            status = copy_job.main(["--album-url", "https://album.example.test", *args])
        create_s3.assert_called_once_with("fake-account", "fake-access", "fake-secret")
        self.assertTrue(s3.closed)
        return status, json.loads(stdout.getvalue()), stderr.getvalue()

    def test_album_pagination_decodes_relative_paths(self):
        responses = []
        for photos, more in (
            ([{"photo_url": "/event-photos/nh%C3%B3m/a%20%231.png"}], True),
            ([{"photo_url": "/event-photos/day2/b.jpg"}], False),
        ):
            response = MagicMock()
            response.__enter__.return_value = response
            response.json.return_value = {"photos": photos, "has_more": more}
            responses.append(response)
        with patch.object(copy_job.requests.Session, "get", side_effect=responses) as get:
            self.assertEqual(
                copy_job._read_album("https://album.example.test/"),
                ["nhóm/a #1.png", "day2/b.jpg"],
            )
        self.assertEqual(
            [request.kwargs["params"] for request in get.call_args_list],
            [{"offset": 0, "limit": 200}, {"offset": 1, "limit": 200}],
        )

    def test_digest_selects_the_right_same_stem_candidate_and_copies_original_last(self):
        contents = photo_bytes(120)
        relative = f"team/a_b__{hashlib.sha256(contents).hexdigest()[:12]}.png"
        candidates = [DrivePhoto("wrong", "a_b.PNG"), DrivePhoto("right", "a:b.png")]
        s3 = FakeS3()
        with (
            patch.object(copy_job, "list_drive_photos", return_value=candidates),
            patch.object(copy_job, "download_drive_photo", side_effect=[photo_bytes(40), contents]) as download,
        ):
            status, summary, _ = self.run_job([relative], s3)
        self.assertEqual(download.call_args_list, [call(photo, {}) for photo in candidates])
        self.assertEqual(status, 0)
        self.assertEqual(summary, {
            "album": 1, "complete": 1, "copied_now": 1, "deferred": 0,
            "failed": 0, "missing_keys": 0,
        })
        self.assertEqual(
            [put["Key"] for put in s3.puts],
            [f"w720/{relative}", f"w1600/{relative}", f"originals/{relative}"],
        )
        for put, expected_size in zip(s3.puts[:2], [(360, 720), (500, 1000)]):
            self.assertEqual(put["ContentType"], "image/jpeg")
            self.assertTrue(put["Body"].startswith(b"\xff\xd8"))
            thumbnail = cv2.imdecode(np.frombuffer(put["Body"], np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(thumbnail.shape[:2], expected_size)
        self.assertEqual(s3.puts[-1]["Body"], contents)
        self.assertEqual(s3.puts[-1]["ContentType"], "image/png")
        self.assertTrue(all(put["CacheControl"] == "public, max-age=31536000, immutable" for put in s3.puts))

    def test_complete_photo_does_not_read_drive_or_upload(self):
        relative = "done__cafecafecafe.jpg"
        keys = [f"{prefix}/{relative}" for prefix in ("w720", "w1600", "originals")]
        s3 = FakeS3(keys)
        with patch.object(copy_job, "list_drive_photos") as drive:
            status, summary, _ = self.run_job([relative], s3)
        drive.assert_not_called()
        self.assertEqual(s3.heads, keys)
        self.assertEqual(s3.puts, [])
        self.assertEqual(status, 0)
        self.assertEqual(summary["complete"], 1)
        self.assertEqual(summary["copied_now"], 0)

    def test_drive_errors_back_off_and_defer_without_stopping_the_copy(self):
        contents = photo_bytes(120)
        blocked = "blocked__cafecafecafe.jpg"
        good = f"good__{hashlib.sha256(contents).hexdigest()[:12]}.png"
        candidates = [DrivePhoto("bad", "blocked.jpg"), DrivePhoto("good", "good.png")]
        s3 = FakeS3()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(copy_job, "list_drive_photos", return_value=candidates),
            patch.object(copy_job, "download_drive_photo", side_effect=[
                DriveImportError("download quota exceeded"), DriveImportError("download quota exceeded"),
                DriveImportError("download quota exceeded"), contents,
            ]) as download,
            patch.object(copy_job.time, "sleep") as sleep,
        ):
            report_path = Path(directory) / "report.json"
            status, summary, progress = self.run_job([blocked, good], s3, "--workers", "1", "--report", str(report_path))
            report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(download.call_args_list, [call(candidates[0], {})] * 3 + [call(candidates[1], {})])
        self.assertEqual(sleep.call_args_list, [call(1), call(2)])
        self.assertEqual(status, 1)
        self.assertEqual(summary, {
            "album": 2, "complete": 1, "copied_now": 1, "deferred": 1,
            "failed": 0, "missing_keys": 3,
        })
        self.assertEqual(report, {
            "deferred": [{"photo": blocked, "reason": "blocked.jpg: download quota exceeded"}],
            "failed": [],
        })
        self.assertIn(f"copied: {good}", progress)

    def test_digest_mismatch_never_uploads(self):
        s3 = FakeS3()
        with (
            patch.object(copy_job, "list_drive_photos", return_value=[DrivePhoto("wrong", "photo.png")]),
            patch.object(copy_job, "download_drive_photo", return_value=photo_bytes(120)),
        ):
            status, summary, progress = self.run_job(["photo__cafecafecafe.png"], s3)
        self.assertEqual(status, 1)
        self.assertEqual(summary["failed"], 1)
        self.assertIn("No Drive candidate matched the album digest", progress)
        self.assertEqual(s3.puts, [])

    def test_partial_upload_resumes_with_only_the_missing_keys(self):
        contents = photo_bytes(120)
        relative = f"photo__{hashlib.sha256(contents).hexdigest()[:12]}.png"
        first, second, original = [f"{prefix}/{relative}" for prefix in ("w720", "w1600", "originals")]
        s3 = FakeS3()
        s3.put_error[second] = s3_error(503, "PutObject")
        with (
            patch.object(copy_job, "list_drive_photos", return_value=[DrivePhoto("id", "photo.png")]),
            patch.object(copy_job, "download_drive_photo", return_value=contents),
        ):
            status, summary, progress = self.run_job([relative], s3)
            self.assertEqual(status, 1)
            self.assertEqual(summary["missing_keys"], 2)
            self.assertEqual(s3.keys, {first})
            self.assertNotIn(R2_ENV["R2_SECRET_ACCESS_KEY"], progress)

            del s3.put_error[second]
            status, summary, _ = self.run_job([relative], s3)
        self.assertEqual(status, 0)
        self.assertEqual(summary["copied_now"], 1)
        self.assertEqual([put["Key"] for put in s3.puts], [first, second, original])

    def test_check_counts_missing_and_checks_every_key_even_after_a_head_error(self):
        album = ["first.jpg", "second.png"]
        s3 = FakeS3({"w720/first.jpg", "originals/second.png"})
        s3.head_error["w1600/first.jpg"] = s3_error(403, "HeadObject")
        with (
            patch.object(copy_job, "list_drive_photos") as listing,
            patch.object(copy_job, "download_drive_photo") as download,
        ):
            status, summary, progress = self.run_job(album, s3, "--check")
        listing.assert_not_called()
        download.assert_not_called()
        self.assertEqual(s3.puts, [])
        self.assertEqual(len(s3.heads), 6)
        self.assertEqual(summary["missing_keys"], 3)
        self.assertEqual(summary["failed"], 2)
        self.assertEqual(status, 1)
        self.assertIn("HEAD w1600/first.jpg: HTTP 403", progress)
        self.assertNotIn(R2_ENV["R2_SECRET_ACCESS_KEY"], progress)

    def test_file_quota_is_deferred_without_retries(self):
        contents = photo_bytes(120)
        relative = f"q__{hashlib.sha256(contents).hexdigest()[:12]}.jpg"
        quota = DriveImportError("Không tải được ảnh q.jpg.")
        quota.__cause__ = RuntimeError(f"{copy_job.DRIVE_FILE_QUOTA} recently.")
        with (
            patch.object(copy_job, "list_drive_photos", return_value=[DrivePhoto("q", "q.jpg")]),
            patch.object(copy_job, "download_drive_photo", side_effect=[quota]) as download,
            patch.object(copy_job.time, "sleep") as sleep,
        ):
            status, summary, _ = self.run_job([relative], FakeS3())
        self.assertEqual(download.call_count, 1)
        sleep.assert_not_called()
        self.assertEqual(status, 1)
        self.assertEqual(summary["deferred"], 1)

    def test_check_exits_zero_only_with_all_keys_and_limit_has_partial_status(self):
        album = ["first.jpg", "second.png"]
        s3 = FakeS3(f"{prefix}/{name}" for prefix in ("w720", "w1600", "originals") for name in album)
        with patch.object(copy_job, "list_drive_photos") as listing:
            status, summary, _ = self.run_job(album, s3, "--check")
            self.assertEqual(status, 0)
            self.assertEqual(summary["complete"], 2)
            self.assertEqual(summary["missing_keys"], 0)
            status, summary, _ = self.run_job(album, s3, "--limit", "1")
            self.assertEqual(status, 1)
            self.assertEqual(summary["album"], 2)
            self.assertEqual(summary["complete"], 1)
            status, summary, progress = self.run_job(album, s3, "--offset", "1", "--limit", "1")
            self.assertEqual(status, 1)
            self.assertEqual(summary["complete"], 1)
            self.assertIn("complete: second.png", progress)
            status, summary, _ = self.run_job(album, s3, "--offset", "1", "--check")
            self.assertEqual(status, 1)
            self.assertEqual(summary["complete"], 1)
        listing.assert_not_called()


if __name__ == "__main__":
    unittest.main()
