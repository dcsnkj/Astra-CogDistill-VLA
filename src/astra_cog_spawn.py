"""Spawn 8 local NPU processes with fixed GLOBAL ranks for a 2x8 cross-instance job.

Mechanism (the one verified earlier on these ModelArts notebooks):
  1. each node reads its 8 real NPU IPs from `hccn_tool -i N -ip -g` (29.83.x.x);
  2. node 0 merges both reports into a static Ascend rank table and writes
     `rank_table.json` (version 1.0, server_count 2, device_ip + rank_id);
  3. every worker inherits `RANK_TABLE_FILE`, so HCCL builds its communication
     domain from the static table instead of the (blocked) host RootInfo socket;
  4. rank addressing for c10d is exchanged through a file-backed Store on the
     shared SFS, because host TCP between the instances does not work.

Ranks are node*8 + local, world size 16. Nothing here transports gradients.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

NPU_IP_RE = re.compile(r"ipaddr:(29\.83\.\d+\.\d+)")
PER_NODE = 8


def npu_ips():
    """Return the 8 NPU device IPs of this host, or raise with the real output."""
    ips = []
    for local in range(PER_NODE):
        out = subprocess.run(
            ["hccn_tool", "-i", str(local), "-ip", "-g"],
            capture_output=True, text=True, timeout=60).stdout
        m = NPU_IP_RE.search(out)
        if not m:
            raise RuntimeError(
                f"npu{local}: unexpected NPU network in hccn_tool output: {out!r}")
        ips.append(m.group(1))
    if len(set(ips)) != PER_NODE:
        raise RuntimeError(f"duplicate NPU IPs on this host: {ips}")
    return ips


def write_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    tmp.replace(path)


def build_rank_table(stage: Path, node: int, ns: argparse.Namespace):
    ips = npu_ips()
    devices = [{"device_id": str(i), "device_ip": ip, "rank_id": str(node * PER_NODE + i)}
               for i, ip in enumerate(ips)]
    host = subprocess.run(["hostname"], capture_output=True, text=True).stdout.strip()
    write_json(stage / f"node_{node}.json",
               {"host": host, "server_id": f"node_{node}", "device": devices})
    print(f"[ranktable] node{node} {host} wrote {len(devices)} devices "
          f"(ranks {node*PER_NODE}..{node*PER_NODE+7})", flush=True)

    if node == 0:
        deadline = time.monotonic() + ns.ranktable_timeout
        reports = [stage / f"node_{i}.json" for i in range(2)]
        while not all(p.is_file() for p in reports):
            if time.monotonic() > deadline:
                missing = [str(p) for p in reports if not p.is_file()]
                raise TimeoutError(f"peer node never reported its NPU IPs: {missing}")
            time.sleep(1)
        servers = [json.loads(p.read_text()) for p in reports]
        for s in servers:
            s.pop("host", None)
        all_ips = [d["device_ip"] for s in servers for d in s["device"]]
        if len(set(all_ips)) != 2 * PER_NODE:
            raise RuntimeError(f"rank table needs 16 unique device IPs, got {len(set(all_ips))}")
        write_json(stage / "rank_table.json",
                   {"server_count": "2", "server_list": servers,
                    "status": "completed", "version": "1.0"})
        print(f"[ranktable] node0 wrote rank_table.json with {len(all_ips)} devices", flush=True)

    table = stage / "rank_table.json"
    deadline = time.monotonic() + ns.ranktable_timeout
    while not table.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError("rank_table.json never appeared")
        time.sleep(1)
    return table


def worker(local, node, store_dir, script, arguments):
    os.environ.update(
        RANK=str(node * PER_NODE + local),
        LOCAL_RANK=str(local),
        WORLD_SIZE=str(2 * PER_NODE),
        LOCAL_WORLD_SIZE=str(PER_NODE),
        ASTRA_STORE_DIR=store_dir,
    )
    # mp.spawn switches the global start method to 'spawn', which would make the
    # trainer's DataLoader workers pickle the dataset -- and the view index holds
    # a live sqlite3.Connection, which is unpicklable. This child is already a
    # fresh process, so force 'fork' here to get the same behaviour as the
    # torchrun-based 8-card runs (forked workers, PID-checked sqlite reuse).
    import torch.multiprocessing as _tmp
    try:
        _tmp.set_start_method("fork", force=True)
    except RuntimeError:
        pass
    sys.argv = [script, *arguments]
    import runpy
    runpy.run_path(script, run_name="__main__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node-rank", type=int, choices=(0, 1), required=True)
    ap.add_argument("--stage", required=True, help="shared dir for node_*.json / rank_table.json")
    ap.add_argument("--store", required=True, help="shared dir for the c10d file Store")
    ap.add_argument("--script", required=True)
    ap.add_argument("--ranktable-timeout", type=int, default=300)
    ap.add_argument("arguments", nargs=argparse.REMAINDER)
    ns = ap.parse_args()

    stage = Path(ns.stage).resolve()
    stage.mkdir(parents=True, exist_ok=True)
    arguments = ns.arguments[1:] if ns.arguments[:1] == ["--"] else ns.arguments

    table = build_rank_table(stage, ns.node_rank, ns)
    os.environ["RANK_TABLE_FILE"] = str(table)
    os.environ.setdefault("HCCL_DETERMINISTIC", "true")
    os.environ.setdefault("HCCL_CONNECT_TIMEOUT", "360")
    os.environ.setdefault("HCCL_EXEC_TIMEOUT", "1800")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    print(f"[spawn] node{ns.node_rank} RANK_TABLE_FILE={table}", flush=True)
    print(f"[spawn] store={ns.store}", flush=True)

    import torch.multiprocessing as mp
    ctx = mp.spawn(worker,
                   args=(ns.node_rank, str(Path(ns.store).resolve()), str(Path(ns.script).resolve()),
                         arguments),
                   nprocs=PER_NODE, join=False)
    try:
        while not ctx.join(timeout=5):
            pass
    except BaseException:
        for child in ctx.processes:
            if child.is_alive():
                child.terminate()
        for child in ctx.processes:
            child.join(timeout=10)
            if child.is_alive():
                child.kill()
                child.join(timeout=10)
        raise
    codes = [p.exitcode for p in ctx.processes]
    bad = [c for c in codes if c]
    print(f"[spawn] node{ns.node_rank} local exit codes={codes}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
