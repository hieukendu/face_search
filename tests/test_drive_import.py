"""Drive listing, filtering, and in-memory downloads."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch, MagicMock, PropertyMock

from src.drive_import import (
    DRIVE_FOLDER_URL,
    DriveImportError,
    DrivePhoto,
    download_drive_photo,
    list_drive_photos,
)


class DriveImportTest(unittest.TestCase):
    def direct_response(self, modified="today", contents=b"new bytes"):
        response = MagicMock()
        response.__enter__.return_value = response
        response.headers = {"Content-Disposition": "attachment; filename=photo.jpg",
                            "Last-Modified": modified, "Content-Length": "9"}
        response.content = contents
        return response

    def test_unchanged_revision_does_not_read_body(self):
        response = self.direct_response()
        type(response).content = PropertyMock(side_effect=AssertionError("body was read"))
        cache = {"version": ["today", "9", None]}
        with patch("src.drive_import._download_session.get", return_value=response):
            self.assertIsNone(download_drive_photo(DrivePhoto("id", "photo.jpg"), cache))

    def test_changed_revision_downloads_new_bytes(self):
        cache = {"version": ["yesterday", "9", None]}
        with patch("src.drive_import._download_session.get", return_value=self.direct_response()):
            self.assertEqual(download_drive_photo(DrivePhoto("id", "photo.jpg"), cache), b"new bytes")
        self.assertEqual(cache["version"], ["today", "9", None])

    def test_missing_revision_does_not_skip_content(self):
        cache = {"version": [None, "9", None]}
        with patch("src.drive_import._download_session.get", return_value=self.direct_response(modified=None)):
            self.assertEqual(download_drive_photo(DrivePhoto("id", "photo.jpg"), cache), b"new bytes")
        self.assertIsNone(cache["version"])

    def test_lists_all_photos_in_subfolders_without_a_50_or_100_file_cap(self):
        files = [SimpleNamespace(id=str(i), path=f"sub/ảnh {i}.PNG") for i in range(151)]
        files.extend([
            SimpleNamespace(id="0", path="same-photo.PNG"),
            SimpleNamespace(id="text", path="notes.txt"),
            SimpleNamespace(id="pdf", path="document.pdf"),
        ])
        with patch("src.drive_import.gdown.download_folder", return_value=files) as listing:
            photos = list_drive_photos()
        self.assertEqual(len(photos), 151)
        self.assertEqual(photos[0].name, "ảnh 0.PNG")
        listing.assert_called_once_with(
            url=DRIVE_FOLDER_URL, skip_download=True, quiet=True, use_cookies=False,
        )

    def test_empty_folder(self):
        with patch("src.drive_import.gdown.download_folder", return_value=[]):
            self.assertEqual(list_drive_photos(), [])

    def test_unreadable_folder_is_an_error_not_an_empty_success(self):
        for failure in (None, RuntimeError("permission denied")):
            with self.subTest(failure=failure):
                options = {"side_effect": failure} if isinstance(failure, Exception) else {"return_value": failure}
                with patch("src.drive_import.gdown.download_folder", **options):
                    with self.assertRaises(DriveImportError):
                        list_drive_photos()

    def test_download_keeps_original_bytes_in_memory(self):
        outputs = []

        def download(**kwargs):
            output = kwargs["output"]
            outputs.append(output)
            self.assertFalse(kwargs["use_cookies"])
            output.write(b"original bytes")
            return output

        with patch("src.drive_import.gdown.download", side_effect=download):
            data = download_drive_photo(DrivePhoto("file-id", "photo.png"))
        self.assertEqual(data, b"original bytes")
        self.assertTrue(outputs[0].closed)

    def test_download_failure_closes_partial_buffer(self):
        outputs = []

        def download(**kwargs):
            output = kwargs["output"]
            outputs.append(output)
            output.write(b"partial")
            raise OSError("network interrupted")

        with patch("src.drive_import.gdown.download", side_effect=download):
            with self.assertRaises(DriveImportError):
                download_drive_photo(DrivePhoto("file-id", "photo.png"))
        self.assertTrue(outputs[0].closed)

    def test_missing_download_content_is_an_error(self):
        with patch("src.drive_import.gdown.download", return_value=None):
            with self.assertRaises(DriveImportError):
                download_drive_photo(DrivePhoto("file-id", "photo.png"))


if __name__ == "__main__":
    unittest.main()
