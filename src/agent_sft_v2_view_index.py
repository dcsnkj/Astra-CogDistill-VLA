"""Build a random-access index for the views/ WebDataset tars.

The 40 tars hold 108,987 PNGs (~37 GB). We never unpack them: this module scans
each tar's headers once (tarfile only seeks over data, it does not read it) and
records, per view key:

    view_key, shard, member, offset, size, width, height, episode_id, step

so a DataLoader worker can seek + read one member in O(1).

Usage:
    python src/agent_sft_v2_view_index.py --out data/agent_sft_v2_A/view_tar_index.sqlite
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
import tarfile
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS views (
    view_key   TEXT PRIMARY KEY,
    shard      TEXT NOT NULL,
    member     TEXT NOT NULL,
    offset     INTEGER NOT NULL,
    size       INTEGER NOT NULL,
    episode_id TEXT,
    step       INTEGER,
    source     TEXT,
    caption    TEXT
);
CREATE INDEX IF NOT EXISTS idx_views_episode ON views(episode_id);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


def build(views_dir: str, metadata_csv: str, out: str) -> dict:
    t0 = time.time()
    # metadata.csv gives episode_id/step/source/caption and a sanity width/height
    meta: dict[str, tuple] = {}
    if metadata_csv and os.path.exists(metadata_csv):
        with open(metadata_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                meta[row["key"]] = (row.get("episode_id"), row.get("step"),
                                    row.get("source"), row.get("caption"),
                                    row.get("width"), row.get("height"),
                                    row.get("shard"))
        print(f"[meta] {len(meta)} rows from {metadata_csv}", flush=True)

    shards = sorted(f for f in os.listdir(views_dir) if f.endswith(".tar"))
    print(f"[tar] {len(shards)} shards in {views_dir}", flush=True)

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)
    rows = []
    seen_shards = set()
    n_member = 0
    for shard in shards:
        path = os.path.join(views_dir, shard)
        with tarfile.open(path, "r:") as tf:
            for m in tf:
                n_member += 1
                if not m.isfile():
                    continue
                name = m.name
                base = os.path.basename(name)
                if not base.endswith(".png"):
                    continue           # sidecar .json
                key = base[:-4]
                md = meta.get(key)
                if md is not None and md[6] and md[6] != shard:
                    print(f"[warn] {key}: metadata shard {md[6]} != {shard}", flush=True)
                rows.append((
                    key, shard, name, int(m.offset_data), int(m.size),
                    md[0] if md else None,
                    int(md[1]) if md and md[1] and str(md[1]).isdigit() else None,
                    md[2] if md else None,
                    md[3] if md else None,
                ))
                seen_shards.add(shard)
                if len(rows) >= 20000:
                    con.executemany("INSERT OR REPLACE INTO views VALUES (?,?,?,?,?,?,?,?,?)", rows)
                    rows.clear()
                    print(f"[scan] {shard} member#{n_member} committed", flush=True)
    if rows:
        con.executemany("INSERT OR REPLACE INTO views VALUES (?,?,?,?,?,?,?,?,?)", rows)

    n_idx = con.execute("SELECT COUNT(*) FROM views").fetchone()[0]
    stats = dict(
        shards=len(shards), shards_with_png=len(seen_shards),
        tar_members=n_member, indexed_png=n_idx, metadata_rows=len(meta),
        built_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_s=round(time.time() - t0, 1),
    )
    missing = sorted(set(meta) - set(
        r[0] for r in con.execute("SELECT view_key FROM views").fetchall()))
    stats["metadata_keys_without_png"] = len(missing)
    stats["metadata_keys_without_png_sample"] = missing[:5]
    con.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)",
                    [(k, str(v)) for k, v in stats.items()
                     if not isinstance(v, list)])
    con.commit()
    con.close()
    os.replace(tmp, out)
    print("[done]", os.path.getsize(out), "bytes", stats, flush=True)
    return stats


class ViewIndex:
    """Random access reader over the tars, one file handle per shard per process.

    Fork safety: DataLoader workers inherit this object. A sqlite3 connection is
    NOT usable across fork, and file offsets are also shared, so every accessor
    checks the PID and re-opens its own connection/handles in a new process.
    """

    def __init__(self, sqlite_path: str, views_dir: str):
        self.sqlite_path = sqlite_path
        self.views_dir = views_dir
        self.cache_size = 64
        self._pid = None
        self.con = None
        self._fh: dict[str, object] = {}
        self._cache: dict[str, bytes] = {}
        self._cache_keys: list[str] = []
        self._ensure_process()

    def _ensure_process(self):
        pid = os.getpid()
        if self._pid == pid and self.con is not None:
            return
        # close inherited handles from the parent process
        for fh in self._fh.values():
            try:
                fh.close()
            except Exception:
                pass
        self._fh = {}
        self._cache = {}
        self._cache_keys = []
        try:
            if self.con is not None:
                self.con.close()
        except Exception:
            pass
        self.con = sqlite3.connect(self.sqlite_path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA query_only=ON")
        self._pid = pid

    def lookup(self, key: str):
        self._ensure_process()
        cur = self.con.execute(
            "SELECT shard, offset, size FROM views WHERE view_key=?", (key,))
        row = cur.fetchone()
        return (row["shard"], row["offset"], row["size"]) if row else None

    def read_bytes(self, key: str) -> bytes | None:
        self._ensure_process()
        if key in self._cache:
            return self._cache[key]
        hit = self.lookup(key)
        if hit is None:
            return None
        shard, offset, size = hit
        fh = self._fh.get(shard)
        if fh is None:
            fh = open(os.path.join(self.views_dir, shard), "rb")
            self._fh[shard] = fh
        fh.seek(offset)
        data = fh.read(size)
        if len(data) != size:
            return None
        self._cache[key] = data
        self._cache_keys.append(key)
        if len(self._cache_keys) > self.cache_size:
            self._cache.pop(self._cache_keys.pop(0), None)
        return data

    def read_image(self, key: str):
        import io
        from PIL import Image
        data = self.read_bytes(key)
        if data is None:
            return None
        try:
            return Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            return None

    def close(self):
        for fh in self._fh.values():
            try:
                fh.close()
            except Exception:
                pass
        self._fh.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-dir",
                    default="data/raw/views")
    ap.add_argument("--metadata", default="data/raw/views/metadata.csv")
    ap.add_argument("--out", default="data/agent_sft_v2_A/view_tar_index.sqlite")
    a = ap.parse_args()
    stats = build(a.views_dir, a.metadata, a.out)

    # verify: read 5 random members back through the index
    vi = ViewIndex(a.out, a.views_dir)
    keys = [r[0] for r in vi.con.execute(
        "SELECT view_key FROM views ORDER BY view_key LIMIT 5").fetchall()]
    for k in keys:
        img = vi.read_image(k)
        print("check", k, None if img is None else img.size)
    vi.close()
    if stats["metadata_keys_without_png"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
