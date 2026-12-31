###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Open a zip archive over HTTP and read single members with range requests.

Used to pull only the frames a subset needs out of a multi-gigabyte public archive.
Each ``RemoteFile`` keeps its own position, so give every thread its own instance.
"""

from __future__ import annotations

import io
import time
import urllib.request
import zipfile


class RemoteFile(io.RawIOBase):
    def __init__(self, url: str, readahead: int = 1 << 18, retries: int = 4):
        self.url = url
        self.readahead = readahead
        self.retries = retries
        self.pos = 0
        self._block_start = 0
        self._block = b""
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        """Bytes ``start..end`` (inclusive). A server that ignores the range or sends a short body is an error."""
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        expected = end - start + 1
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    status = response.status
                    data = response.read()
            except Exception:
                if attempt + 1 == self.retries:
                    raise
                time.sleep(2**attempt)
                continue
            if status != 206:
                raise OSError(f"{self.url}: range request bytes={start}-{end} got HTTP {status}, not 206")
            if len(data) == expected:
                return data
            if attempt + 1 == self.retries:
                raise OSError(
                    f"{self.url}: range bytes={start}-{end} returned {len(data)} of {expected} bytes"
                )
            time.sleep(2**attempt)
        raise RuntimeError("unreachable")

    def read(self, size: int = -1) -> bytes:
        if size < 0 or self.pos + size > self.size:
            size = self.size - self.pos
        if size <= 0:
            return b""
        start, end = self.pos, self.pos + size - 1
        if not (self._block_start <= start and end < self._block_start + len(self._block)):
            fetch_end = min(self.size - 1, max(end, start + self.readahead - 1))
            self._block = self._fetch(start, fetch_end)
            self._block_start = start
        offset = start - self._block_start
        data = self._block[offset : offset + size]
        self.pos = end + 1
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(RemoteFile(url))
