"""List the files of Hugging Face dataset repositories with their sizes and LFS SHA-256 (metadata only).

Hugging Face stores large files in LFS, and an LFS object id is the SHA-256 of the file's bytes. Two independent
uploads with the same SHA-256 and the original publisher's byte count are strong evidence of a verbatim copy. Small
files are stored as ordinary repository blobs; `blob_oid` is then the blob's SHA-1 (of "blob <size>\\0" + bytes).

    python scripts/sprint/a16-datasets/hf_listing.py OWNER/NAME [OWNER/NAME ...]
"""

import json
import sys
import urllib.request

UA = {"User-Agent": "fraud-detection-research-metadata-check"}


def files(repo: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:  # noqa: S310
        tree = json.load(r)
    out = []
    for x in tree:
        if x.get("type") == "file":
            out.append({"repo": repo, "path": x["path"], "bytes": x.get("size"),
                        "lfs_sha256": (x.get("lfs") or {}).get("oid"), "blob_oid": x.get("oid")})
    return out


if __name__ == "__main__":
    print(json.dumps([f for repo in sys.argv[1:] for f in files(repo)], indent=1))
