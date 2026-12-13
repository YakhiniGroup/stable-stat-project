#!/usr/bin/env python3
"""Download original CIFAR-10H annotations and the public CIFAR-10 test images."""
from pathlib import Path
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

def retrieve(url, name, expected_md5=None):
    path = DATA / name
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".partial")
        with urlopen(Request(url, headers={"User-Agent":"SPVC-validation/1.0"}), timeout=45) as response, temporary.open("wb") as handle:
            size = 0
            next_report = 25_000_000
            while block := response.read(1024 * 1024):
                handle.write(block)
                size += len(block)
                if size >= next_report:
                    print(f"{name}: {size/1e6:.0f} MB", flush=True)
                    next_report += 25_000_000
        temporary.replace(path)
    digest = hashlib.sha256()
    md5 = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
            md5.update(block)
    if expected_md5 is not None and md5.hexdigest() != expected_md5:
        raise ValueError(f"Published MD5 mismatch for {name}")
    result = dict(filename=name,url=url,bytes=path.stat().st_size,sha256=digest.hexdigest(),md5=md5.hexdigest())
    print(json.dumps(result), flush=True)
    return result

def main():
    commit = "389f22d9d300ec71a4c44735d46f550c94b957ab"
    prefix = f"https://raw.githubusercontent.com/jcpeterson/cifar-10h/{commit}/"
    requests = [
        (prefix+"data/cifar10h-raw.zip", "cifar10h-raw.zip", None),
        (prefix+"LICENSE.txt", "CIFAR10H_LICENSE.txt", None),
        (prefix+"README.md", "CIFAR10H_README.txt", None),
        ("https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet", "cifar10-test.parquet", None),
    ]
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(retrieve, *request) for request in requests]
        files = [future.result() for future in futures]
    assert files[-1]["sha256"] == "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"
    (DATA / "source_manifest.json").write_text(json.dumps({"cifar10h_commit":commit,"files":files},indent=2)+"\n")

if __name__ == "__main__":
    main()
