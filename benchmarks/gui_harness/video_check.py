"""Offline verification of presentation timestamps and full H.264 decoding."""

import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parent


def scan(entry):
    video = root / "clips" / entry["trial"] / "screen.mp4"
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert entry["video_sha256"] == digest
    timing = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            str(video),
        ],
        text=True,
    )
    frames = sorted(map(float, timing.splitlines()))
    assert len(frames) == round(entry["duration"] * 20)
    assert all(abs(t - i / 20) < 1e-5 for i, t in enumerate(frames))
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(video),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    result = dict(trial=entry["trial"], video_sha256=digest, frames=len(frames), fps=20, full_decode="ok")
    print(result["trial"], len(frames), flush=True)
    return result


def main():
    out = root / "checks" / "decode.csv"
    rows = json.loads((root / "checks/trials.json").read_text())
    cache = {}
    if out.exists():
        with out.open() as f:
            cache = {(c["trial"], c["video_sha256"]): c for c in csv.DictReader(f)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        fresh = [r for r in rows if (r["trial"], r["video_sha256"]) not in cache]
        for r in pool.map(scan, fresh):
            cache[r["trial"], r["video_sha256"]] = r
    data = [cache[r["trial"], r["video_sha256"]] for r in rows]
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print("files", len(data), "frames", sum(int(r["frames"]) for r in data))


if __name__ == "__main__":
    main()
