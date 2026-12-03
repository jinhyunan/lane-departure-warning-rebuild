"""Fetch the annotated JPEG members of the public TuSimple ZIP and verify their ZIP CRC."""

import json
import struct
import subprocess
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import requests
from prepare_tusimple_pilot import DATA, TRAIN, fetch
from remotezip import RemoteZip
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL = "https://www.kaggle.com/api/v1/datasets/download/manideep1108/tusimple"
LOCAL = threading.local()


def fetch_member(url, info, dest):
    if dest.exists() and zlib.crc32(dest.read_bytes()) == info.CRC:
        return
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
                )
            ),
        )
    start = info.header_offset
    end = start + 30 + len(info.filename.encode()) + 1024 + info.compress_size
    r = LOCAL.session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 60))
    # Signed download URLs should never appear in logs or saved manifests.
    if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
        raise ValueError(f"range unavailable for {info.filename}, HTTP {r.status_code}")
    block = r.content
    if block[:4] != b"PK\x03\x04":
        raise ValueError(f"invalid ZIP header for {info.filename}")
    name_len, extra_len = struct.unpack_from("<HH", block, 26)
    offset = 30 + name_len + extra_len
    payload = block[offset : offset + info.compress_size]
    if info.compress_type == 8:
        payload = zlib.decompress(payload, -15)
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"ZIP CRC/size mismatch: {info.filename}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download")
    tmp.write_bytes(payload)
    tmp.replace(dest)


def main():
    headers = subprocess.check_output(
        ["curl", "-fsS", "-r", "0-3", "-D", "-", "-o", "/dev/null", URL]
    ).decode()
    url = next(
        line.split(":", 1)[1].strip()
        for line in headers.splitlines()
        if line.lower().startswith("location:")
    )
    jobs = []
    with RemoteZip(url, initial_buffer_size=16777216) as archive:
        for label in [*TRAIN, "test_label.json"]:
            section = "test_set" if label == "test_label.json" else "train_set"
            for line in fetch(label).read_text().splitlines():
                path = json.loads(line)["raw_file"]
                info = archive.getinfo(f"TUSimple/{section}/{path}")
                jobs.append((url, info, DATA / path))
    with ThreadPoolExecutor(max_workers=24) as pool:
        for i, _ in enumerate(pool.map(lambda job: fetch_member(*job), jobs), 1):
            if i % 500 == 0:
                print(f"Verified {i}/{len(jobs)} annotated JPEGs", flush=True)


if __name__ == "__main__":
    main()
