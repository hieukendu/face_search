"""Copy an existing album from Google Drive to Cloudflare R2."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from urllib.parse import unquote, urlsplit

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.drive_import import (
    IMAGE_SUFFIXES, DriveImportError, DrivePhoto, album_name_parts,
    download_drive_photo, list_drive_photos,
)
from src.thumbnails import render_thumbnail_bytes


CACHE_CONTROL = "public, max-age=31536000, immutable"
R2_ENV = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
PHOTO_URL_PREFIX = "/event-photos/"


@dataclass
class PhotoResult:
    relative: str
    missing_keys: list[str] = field(default_factory=list)
    error: str | None = None
    deferred: bool = False
    copied: bool = False

    @property
    def complete(self) -> bool:
        return not self.missing_keys and self.error is None


def _read_album(base_url: str) -> list[str]:
    photos: dict[str, None] = {}
    offset = 0
    with requests.Session() as session:
        while True:
            with session.get(
                base_url.rstrip("/") + "/photos",
                params={"offset": offset, "limit": 200},
                timeout=(10, 60),
            ) as response:
                response.raise_for_status()
                data = response.json()
            page = data["photos"]
            for photo in page:
                path = urlsplit(photo["photo_url"]).path
                if not path.startswith(PHOTO_URL_PREFIX):
                    raise ValueError("Album returned a photo_url outside /event-photos/.")
                relative = unquote(path[len(PHOTO_URL_PREFIX):])
                if (
                    any(part in {"", ".", ".."} for part in relative.split("/"))
                    or "\\" in relative or "\x00" in relative
                    or Path(relative).suffix.lower() not in IMAGE_SUFFIXES
                ):
                    raise ValueError("Album returned an invalid photo path.")
                photos[relative] = None
            if not data["has_more"]:
                return list(photos)
            if not page:
                raise ValueError("Album returned an empty page with has_more set.")
            offset += len(page)


def _create_s3(account_id: str, access_key_id: str, secret_access_key: str):
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        region_name="auto",
        aws_access_key_id=access_key_id,
        aws_secret_access_key=secret_access_key,
    )


def _s3_error(exc: Exception) -> str:
    # S3 error messages can echo authentication details. Report the status only.
    response = getattr(exc, "response", {})
    status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return f"HTTP {status}" if isinstance(status, int) else type(exc).__name__


def _check_photo(s3, bucket: str, relative: str) -> PhotoResult:
    from botocore.exceptions import BotoCoreError, ClientError

    result = PhotoResult(relative)
    errors = []
    for prefix in ("w720", "w1600", "originals"):
        key = f"{prefix}/{relative}"
        try:
            s3.head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
                result.missing_keys.append(key)
            else:
                errors.append(f"HEAD {key}: {_s3_error(exc)}")
        except BotoCoreError as exc:
            errors.append(f"HEAD {key}: {_s3_error(exc)}")
    if errors:
        result.error = " | ".join(errors)
    return result


# Drive's per-file quota message: the file stays refused for up to a day, so a retry only spends requests.
DRIVE_FILE_QUOTA = "Too many users have viewed or downloaded this file"


def _download_with_retry(photo: DrivePhoto) -> bytes:
    for delay in (1, 2, None):
        try:
            # An empty revision cache makes the helper try Drive's direct download address first, as the import does.
            # With None it went straight to gdown's page scraping, which failed for most files on 1 Dec ("Cannot
            # retrieve the public link") while the direct address served the same files.
            contents = download_drive_photo(photo, {})
            if not contents:
                raise DriveImportError("Drive returned no photo data.")
            return contents
        except DriveImportError as exc:
            if delay is None or DRIVE_FILE_QUOTA in str(exc.__cause__ or exc):
                raise
            time.sleep(delay)


def _drive_error(exc: DriveImportError) -> str:
    return " ".join(str(exc.__cause__ or exc).split())


def _find_original(relative: str, candidates: dict[tuple[str, str], list[DrivePhoto]]) -> bytes:
    path = Path(relative)
    stem, marker, digest = path.stem.rpartition("__")
    if not marker or not re.fullmatch(r"[0-9a-f]{12}", digest):
        raise ValueError("Album filename does not contain a 12-character SHA-256 digest.")
    photos = candidates.get((stem, path.suffix.lower()), [])
    if not photos:
        raise ValueError("No Drive filename matches the album stem and suffix.")
    errors = []
    for photo in photos:
        try:
            contents = _download_with_retry(photo)
        except DriveImportError as exc:
            errors.append(f"{photo.name}: {_drive_error(exc)}")
            continue
        if hashlib.sha256(contents).hexdigest()[:12] == digest:
            return contents
        del contents
    if errors:
        raise DriveImportError(" | ".join(errors))
    raise ValueError(f"No Drive candidate matched the album digest {digest}.")


def _copy_photo(s3, bucket: str, candidates, result: PhotoResult) -> PhotoResult:
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        original = _find_original(result.relative, candidates)
    except DriveImportError as exc:
        result.error = str(exc)
        result.deferred = True
        return result
    except ValueError as exc:
        result.error = str(exc)
        return result

    original_type = "image/png" if Path(result.relative).suffix.lower() == ".png" else "image/jpeg"
    for key in result.missing_keys.copy():
        prefix = key.split("/", 1)[0]
        if prefix == "originals":
            body, content_type = original, original_type
        else:
            try:
                body = render_thumbnail_bytes(original, int(prefix[1:]))
            except Exception as exc:
                result.error = f"Render {key}: {exc}"
                return result
            content_type = "image/jpeg"
        try:
            s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
                CacheControl=CACHE_CONTROL,
            )
        except (BotoCoreError, ClientError) as exc:
            result.error = f"PUT {key}: {_s3_error(exc)}"
            return result
        result.missing_keys.remove(key)
        del body
    result.copied = True
    return result


def _positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _non_negative_integer(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return number


def _progress(result: PhotoResult) -> None:
    if result.complete:
        status = "copied" if result.copied else "complete"
        reason = ""
    elif result.error:
        status = "deferred" if result.deferred else "failed"
        reason = f" ({result.error})"
    else:
        status = "missing"
        reason = f" ({len(result.missing_keys)} keys)"
    print(f"{status}: {result.relative}{reason}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--album-url", required=True, help="Base URL of the live service.")
    parser.add_argument("--workers", type=_positive_integer, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=_positive_integer, help="Process only the first N photos.")
    mode.add_argument("--check", action="store_true", help="Check all keys without copying photos.")
    parser.add_argument("--report", type=Path, help="Write a JSON report of incomplete photos.")
    parser.add_argument(
        "--offset", type=_non_negative_integer, default=0,
        help="Start at this album position (0 = newest). Drive may refuse one part of the album for a day.",
    )
    args = parser.parse_args(argv)

    unset = [name for name in R2_ENV if not os.environ.get(name)]
    if unset:
        parser.error("Set these environment variables: " + ", ".join(unset))
    account_id, access_key_id, secret_access_key, bucket = (os.environ[name] for name in R2_ENV)
    try:
        album = _read_album(args.album_url)
    except requests.HTTPError as exc:
        print(f"Cannot read the album. HTTP {exc.response.status_code}.", file=sys.stderr)
        return 1
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        print(f"Cannot read the album ({type(exc).__name__}).", file=sys.stderr)
        return 1
    try:
        s3 = _create_s3(account_id, access_key_id, secret_access_key)
    except Exception as exc:
        print(f"Cannot configure the R2 client ({type(exc).__name__}).", file=sys.stderr)
        return 1

    end = None if args.limit is None else args.offset + args.limit
    selected = album[args.offset:end]
    print(
        f"Checking {len(selected)} of {len(album)} album photos (from position {args.offset}).",
        file=sys.stderr, flush=True,
    )
    results = []
    pending = []
    with closing(s3), ThreadPoolExecutor(max_workers=args.workers) as executor:
        for result in executor.map(partial(_check_photo, s3, bucket), selected):
            if result.missing_keys and result.error is None and not args.check:
                pending.append(result)
            else:
                results.append(result)
                _progress(result)
        if pending:
            try:
                candidates = defaultdict(list)
                for photo in list_drive_photos():
                    candidates[album_name_parts(photo.name)].append(photo)
            except DriveImportError as exc:
                for result in pending:
                    result.error = f"Drive folder: {_drive_error(exc)}"
                    result.deferred = True
                    results.append(result)
                    _progress(result)
            else:
                print(f"Copying {len(pending)} photos from Drive.", file=sys.stderr, flush=True)
                for result in executor.map(partial(_copy_photo, s3, bucket, candidates), pending):
                    results.append(result)
                    _progress(result)

    report = {"deferred": [], "failed": []}
    for result in results:
        if not result.complete:
            group = "deferred" if result.deferred else "failed"
            report[group].append({
                "photo": result.relative,
                "reason": result.error or "Missing keys: " + ", ".join(result.missing_keys),
            })
    summary = {
        "album": len(album),
        "complete": sum(result.complete for result in results),
        "copied_now": sum(result.copied for result in results),
        "deferred": len(report["deferred"]),
        "failed": len(report["failed"]),
        "missing_keys": sum(len(result.missing_keys) for result in results),
    }
    print(json.dumps(summary))
    if args.report:
        try:
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Cannot write the report ({type(exc).__name__}).", file=sys.stderr)
            return 1
    return 0 if summary["complete"] == summary["album"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
