"""Read event photos from the one configured, shared Google Drive folder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import gdown
import requests


DRIVE_FOLDER_ID = "1Fw76RVGWqtaKqCVBnDi3TR3oFqOfHLd_"
DRIVE_FOLDER_URL = f"https://drive.google.com/drive/folders/{DRIVE_FOLDER_ID}"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DRIVE_IMAGE_SUFFIXES = IMAGE_SUFFIXES | {".nef"}
_download_session = requests.Session()


class DriveImportError(RuntimeError):
    """The configured folder or one of its photos could not be read."""


@dataclass(frozen=True)
class DrivePhoto:
    file_id: str
    name: str


def album_name_parts(name: str) -> tuple[str, str]:
    """Return the stem and suffix used around the digest in an album filename."""
    path = Path(name)
    # Drive allows characters that Windows filenames cannot use.
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", path.stem)
    return stem.strip(" .")[:100] or "photo", path.suffix.lower()


def list_drive_photos() -> list[DrivePhoto]:
    """List all supported photos, including subfolders, without downloading."""
    try:
        files = gdown.download_folder(
            url=DRIVE_FOLDER_URL,
            skip_download=True,
            quiet=True,
            use_cookies=False,
        )
        if files is None:
            raise DriveImportError("Google Drive không trả về danh sách tệp.")
        photos = {}
        for file in files:
            name = file.path.replace("\\", "/").rsplit("/", 1)[-1]
            if Path(name).suffix.lower() in DRIVE_IMAGE_SUFFIXES:
                photos.setdefault(file.id, DrivePhoto(file.id, name))
        return list(photos.values())
    except Exception as exc:
        raise DriveImportError(
            "Không đọc được thư mục Google Drive. Kiểm tra kết nối và quyền "
            "chia sẻ thư mục cùng các ảnh: Bất kỳ ai có đường liên kết → Người xem."
        ) from exc


def download_drive_photo(photo: DrivePhoto, cache: dict | None = None) -> bytes | None:
    """Read original bytes, or return None for a validated cached revision."""
    # Public direct downloads expose a revision without reading the body.
    # The caller validates the local file/index before supplying a cached version.
    if cache is not None:
        try:
            with _download_session.get(
                "https://drive.usercontent.google.com/download",
                params={"id": photo.file_id, "export": "download", "confirm": "t"},
                stream=True, timeout=(10, 60),
            ) as response:
                response.raise_for_status()
                if "attachment" in response.headers.get("Content-Disposition", ""):
                    modified = response.headers.get("Last-Modified")
                    version = [modified, response.headers.get("Content-Length"),
                               response.headers.get("X-Goog-Hash")]
                    if modified and cache.get("version") == version:
                        return None
                    contents = response.content
                    cache["version"] = version if modified else None
                    return contents
        except requests.RequestException:
            pass  # Keep gdown's confirmation/permission handling as fallback.
        cache["version"] = None
    try:
        with BytesIO() as output:
            gdown.download(
                id=photo.file_id, output=output, quiet=True, use_cookies=False, timeout=(10, 60),
            )
            if not output.tell():
                raise DriveImportError("Google Drive không trả về nội dung ảnh.")
            return output.getvalue()
    except Exception as exc:
        raise DriveImportError(
            f"Không tải được ảnh {photo.name}. Kiểm tra quyền tải xuống và thử lại."
        ) from exc
