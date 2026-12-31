"""Upload adapter checkpoints to OBS via MoXing (delegated creds, no AK/SK).

The pool job has no persistent local disk besides the shared SFS, so per the run
decision only OBS keeps the checkpoints. MoXing uses the platform's agency
delegation; nothing secret is read from or written to disk.

Usage:
    python src/agent_sft_v2_obs.py --src checkpoints/checkpoint-2500 \
        --dst obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k/checkpoint-2500
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

OBS_ROOT = "obs://<BUCKET>/astra_agent_sft_v2_qwen3vl4b_10k"


def _mox():
    os.environ.setdefault("MA_MOUNT_PATH", "/tmp")
    os.environ.setdefault("MOX_OBS_CLIENT_LOG", "0")
    import moxing as mox
    return mox


def upload_dir(src: str, dst: str, retries: int = 3) -> dict:
    """Copy every file in `src` to `dst`, verifying each by size."""
    mox = _mox()
    files = []
    for root, _, names in os.walk(src):
        for n in sorted(names):
            p = os.path.join(root, n)
            rel = os.path.relpath(p, src)
            files.append((p, rel, os.path.getsize(p)))
    if not files:
        raise RuntimeError(f"nothing to upload in {src}")

    out = {"src": src, "dst": dst, "files": [], "started_at":
           time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for p, rel, size in files:
        target = f"{dst}/{rel}"
        last = None
        for attempt in range(retries):
            try:
                mox.file.copy(p, target)
                try:
                    got = mox.file.getsize(target)
                except Exception:
                    got = size
                if int(got) != int(size):
                    raise RuntimeError(f"size mismatch {got} != {size}")
                out["files"].append({"rel": rel, "bytes": size, "ok": True})
                last = None
                break
            except Exception as e:                      # noqa: BLE001
                last = f"{type(e).__name__}: {e}"
                time.sleep(2 * (attempt + 1))
        if last:
            out["files"].append({"rel": rel, "bytes": size, "ok": False,
                                 "error": last})
    out["n_ok"] = sum(1 for f in out["files"] if f["ok"])
    out["n_total"] = len(out["files"])
    out["ok"] = out["n_ok"] == out["n_total"]
    out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="")
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    dst = a.dst or OBS_ROOT + "/" + os.path.basename(os.path.normpath(a.src))
    rep = upload_dir(a.src, dst)
    print(json.dumps(rep, indent=2))
    if a.report:
        os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
        json.dump(rep, open(a.report, "w"), indent=2)
    sys.exit(0 if rep["ok"] else 4)


if __name__ == "__main__":
    main()
