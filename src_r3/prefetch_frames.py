"""Pre-extract the exact frames each step needs, into a JPEG cache.

Training repeatedly decodes the same mp4 with ffmpeg which saturates the CPU
(load average >200 with 8 workers). Caching the frames once makes the dataloader
pure I/O.
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from video_utils import frame_at

CAMS = ("head", "left_wrist", "right_wrist")


def extract_one(task):
    ep, fidx, vroot, croot, size = task
    outdir = os.path.join(croot, ep)
    made = 0
    for c in CAMS:
        dst = os.path.join(outdir, f"{fidx}_{c}.jpg")
        if os.path.exists(dst):
            continue
        src = os.path.join(vroot, ep, c + ".mp4")
        if not os.path.exists(src):
            continue
        im = frame_at(src, fidx, size=(size, size))
        if im is not None:
            os.makedirs(outdir, exist_ok=True)
            im.save(dst, quality=90)
            made += 1
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/steps_enriched.jsonl")
    ap.add_argument("--video-root", default="data/raw/videos")
    ap.add_argument("--cache-root", default="data/frame_cache")
    ap.add_argument("--size", type=int, default=336)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.cache_root, exist_ok=True)

    rows = [json.loads(l) for l in open(args.manifest)]
    rows = [r for r in rows if r["supervise"] and r["action"]
            and r["action"].get("parsed")]
    have = {d for d in os.listdir(args.video_root)
            if all(os.path.exists(os.path.join(args.video_root, d, c + ".mp4")) for c in CAMS)}
    rows = [r for r in rows if r["episode_id"] in have]
    if args.limit:
        rows = rows[:args.limit]
    # de-duplicate (episode, frame) pairs: many steps share a frame index
    uniq = sorted({(r["episode_id"], int(r.get("frame_index") or 0)) for r in rows})
    tasks = [(ep, fi, args.video_root, args.cache_root, args.size) for ep, fi in uniq]
    print(f"steps={len(rows)} unique_frames={len(tasks)} episodes_with_video={len(have)}",
          flush=True)
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, n in enumerate(ex.map(extract_one, tasks, chunksize=16), 1):
            done += n
            if i % 1000 == 0:
                print(f"{i}/{len(tasks)} frames, {done} images, {time.time()-t0:.0f}s",
                      flush=True)
    print(f"FRAMES_DONE unique={len(tasks)} images={done} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
