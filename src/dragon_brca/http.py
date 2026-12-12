"""Plain file downloads over HTTP.

Write each download to ``<dest>.part`` and rename it to ``<dest>`` after the
response finishes. If an interruption leaves a partial file, the next attempt
overwrites it and downloads the entire response.
"""

import os
from collections.abc import Callable
from pathlib import Path

import httpx

# Give the GDC time to start sending an archive it compresses on demand.
DEFAULT_TIMEOUT = httpx.Timeout(30.0, read=300.0)


def part_path(dest: Path) -> Path:
    """Return the temporary path used while writing ``dest``."""
    return dest.with_name(dest.name + ".part")


def save_response(
    response: httpx.Response,
    dest: Path,
    on_chunk: Callable[[int], None] | None = None,
) -> Path:
    """Write an open streaming response to ``dest`` atomically.

    After writing each chunk, call ``on_chunk`` with its size in bytes.
    The callback can report progress or raise an exception to abort.
    """
    response.raise_for_status()
    part = part_path(dest)

    try:
        with open(part, "wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)
                if on_chunk is not None:
                    on_chunk(len(chunk))
    except BaseException:
        # Clean up the partial file even on KeyboardInterrupt.
        part.unlink(missing_ok=True)
        raise
    # The temporary and final paths share a directory, so the rename is atomic.
    os.replace(part, dest)
    return dest


def download_file(url: str, dest: Path, client: httpx.Client | None = None) -> Path:
    """Download ``url`` to ``dest`` (GET, following redirects).

    Skips the download if ``dest`` already exists.
    """
    if dest.exists():
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    if client is None:
        with httpx.Client(timeout=DEFAULT_TIMEOUT, follow_redirects=True) as own_client:
            return download_file(url, dest, own_client)

    with client.stream("GET", url, follow_redirects=True) as response:
        return save_response(response, dest)
