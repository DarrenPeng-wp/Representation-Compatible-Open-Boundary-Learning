import argparse
from pathlib import Path
import time
import urllib.request
import sys


url = "https://human-movement.is.tue.mpg.de/babel_feats_labels.tar.gz"

parser = argparse.ArgumentParser(
    description="Download the official BABEL feature/label archive."
)
parser.add_argument(
    "--output",
    required=True,
    help="Path to save babel_feats_labels.tar.gz."
)
args = parser.parse_args()

out = Path(args.output)
part = Path(str(out) + ".part")

chunk_size = 1024 * 1024 * 8
max_retries = 100

def head_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        size = int(r.headers.get("Content-Length"))
        accept_ranges = r.headers.get("Accept-Ranges")
        print(f"[HEAD] size={size} accept_ranges={accept_ranges}", flush=True)
        return size

remote_size = head_size(url)
out.parent.mkdir(parents=True, exist_ok=True)

if out.exists() and out.stat().st_size == remote_size:
    print(f"[DONE] already complete: {out} size={out.stat().st_size}", flush=True)
    sys.exit(0)

for attempt in range(1, max_retries + 1):
    existing = part.stat().st_size if part.exists() else 0

    if existing == remote_size:
        part.rename(out)
        print(f"[DONE] renamed complete file: {out}", flush=True)
        sys.exit(0)

    if existing > remote_size:
        print(
            f"[WARN] partial file is larger than remote file; restarting: {part}",
            flush=True
        )
        part.unlink()
        existing = 0

    headers = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    print(f"[TRY {attempt}] existing={existing} / {remote_size} ({existing / remote_size * 100:.2f}%)", flush=True)

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            if existing > 0 and r.status == 206:
                mode = "ab"
            elif existing > 0:
                print(
                    "[WARN] server did not honor Range; restarting download.",
                    flush=True
                )
                mode = "wb"
            else:
                mode = "wb"

            last_print = time.time()
            downloaded_this_try = 0

            with part.open(mode) as f:
                while True:
                    chunk = r.read(chunk_size)
                    if not chunk:
                        break

                    f.write(chunk)
                    downloaded_this_try += len(chunk)

                    now = time.time()
                    if now - last_print >= 10:
                        cur = part.stat().st_size
                        print(
                            f"[PROGRESS] {cur}/{remote_size} bytes "
                            f"({cur / remote_size * 100:.2f}%)",
                            flush=True
                        )
                        last_print = now

        cur = part.stat().st_size
        print(f"[TRY {attempt} DONE] current={cur} downloaded_this_try={downloaded_this_try}", flush=True)

        if cur == remote_size:
            part.rename(out)
            print(f"[DONE] complete: {out} size={out.stat().st_size}", flush=True)
            sys.exit(0)

    except Exception as e:
        print(f"[WARN] attempt {attempt} failed: {repr(e)}", flush=True)
        time.sleep(min(60, 5 * attempt))

raise RuntimeError(f"download failed after {max_retries} retries")
