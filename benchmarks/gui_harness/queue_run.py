"""A host is leased for a full pair. Only the new session processes receive an in-memory key."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def start(pair):
    alias, _, _, order = pair
    for variant in order:
        trial = f"{plan['id']}-{alias}-{variant}"
        folder = Path("clips") / trial
        if folder.exists():
            print("reserved", trial, flush=True)
            continue
        if not Path("state", alias + ".ready").exists():
            print("not ready", trial, flush=True)
            return
        print(time.time(), "begin", trial, flush=True)
        with (Path("logs") / (trial + ".log")).open("xb") as log:
            p = subprocess.run(
                [sys.executable, "-u", str(Path(__file__).with_name("session.py")), config, alias, variant],
                input=credential,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
        if p.returncode:
            print("error", trial, p.returncode, flush=True)
            if not Path("state", alias + ".verdict").is_file():
                return
        if (folder / "report.json").exists():
            d = json.loads((folder / "report.json").read_text())
            print(time.time(), "end", trial, d.get("verdict"), d.get("stop"), flush=True)


if __name__ == "__main__":
    config = sys.argv[1]
    plan = json.loads(Path(config).read_text())
    credential = sys.stdin.buffer.readline()
    if not credential.strip():
        raise ValueError("credential")
    subset = sys.argv[3:]
    pairs = [row for row in plan["orders"] if not subset or row[0] in subset]
    assert len({p[0] for p in pairs}) == len(pairs)
    with ThreadPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        list(pool.map(start, pairs))
