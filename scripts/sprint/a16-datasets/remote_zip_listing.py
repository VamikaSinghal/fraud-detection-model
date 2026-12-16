"""List a remote zip's members (name, CRC-32, sizes) with HTTP range requests, without downloading the archive.

Used before any download to check what a mirror really contains: a member whose uncompressed size equals the byte
count the original publisher reports is the first piece of evidence that the mirror is a verbatim copy.

    python scripts/sprint/a16-datasets/remote_zip_listing.py URL [URL ...]

Only the HEAD response and the archive's last 64 KiB plus its central directory are fetched. Prints JSON.
"""

import json
import struct
import sys
import urllib.request

UA = {"User-Agent": "fraud-detection-research-metadata-check"}


def _get(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", **UA})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - URL given on the command line
        return r.read()


def listing(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as r:  # noqa: S310
        size = int(r.headers["Content-Length"])
        final_url = r.geturl()
    tail = _get(final_url, max(0, size - 65536), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        return {"url": url, "bytes": size, "error": "no end-of-central-directory record in the last 64 KiB"}
    _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
    cd = _get(final_url, cd_off, cd_off + cd_size - 1)
    members, p = [], 0
    while p + 46 <= len(cd) and cd[p:p + 4] == b"PK\x01\x02":
        f = struct.unpack("<IHHHHHHIIIHHHHHII", cd[p:p + 46])
        method, mdate, crc, csize, usize, fnlen, exlen, cmlen = f[4], f[6], f[7], f[8], f[9], f[10], f[11], f[12]
        name = cd[p + 46:p + 46 + fnlen].decode("utf-8", "replace")
        extra = cd[p + 46 + fnlen:p + 46 + fnlen + exlen]
        q = 0
        while q + 4 <= len(extra):  # ZIP64 extended information: the real sizes when the 32-bit fields are saturated
            hid, hlen = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals, k = extra[q + 4:q + 4 + hlen], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k:k + 8])[0]; k += 8
            q += 4 + hlen
        members.append({"name": name, "method": method, "crc32": f"{crc:08x}", "compressed": csize,
                        "uncompressed": usize,
                        "date": f"{(mdate >> 9) + 1980}-{(mdate >> 5) & 15:02d}-{mdate & 31:02d}"})
        p += 46 + fnlen + exlen + cmlen
    return {"url": url, "bytes": size, "entries": n_total, "members": members}


if __name__ == "__main__":
    print(json.dumps([listing(u) for u in sys.argv[1:]], indent=1))
