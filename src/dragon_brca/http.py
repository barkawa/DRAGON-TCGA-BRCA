"""Plain file downloads over HTTP.

A download is first written to ``<dest>.part`` and renamed to ``<dest>`` only
when it is complete. So a file with its final name is always complete, and an
interrupted download leaves at most a ``.part`` file, which the next run
overwrites. Partial downloads are never resumed; that keeps the code simple,
and the files are small enough to download again.
"""

import os
from collections.abc import Callable
from pathlib import Path

import httpx

# Generous read timeout: the GDC compresses batch archives on the fly and can
# be slow to send the first bytes.
DEFAULT_TIMEOUT = httpx.Timeout(30.0, read=300.0)


def part_path(dest: Path) -> Path:
    """The temporary path a download is written to before it is complete."""
    return dest.with_name(dest.name + ".part")


def save_response(
    response: httpx.Response,
    dest: Path,
    on_chunk: Callable[[int], None] | None = None,
) -> Path:
    """Stream an (opened, streaming) response body to ``dest`` atomically.

    ``on_chunk`` is called with the size of each received chunk; it can be used
    for progress bars, or raise an exception to abort the download.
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
        # Includes KeyboardInterrupt: never leave a half-written file behind.
        part.unlink(missing_ok=True)
        raise
    # os.replace is atomic on the same file system: dest appears complete or
    # not at all.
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
