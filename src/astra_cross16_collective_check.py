"""16-rank cross-instance HCCL correctness probe (no model, no data).

Checks the two things that actually failed before on these notebooks:
  * FP32 / BF16 all_reduce across all 16 NPUs of two independent instances;
  * broadcast from rank 0.
Each rank writes a JSON line so the driver can prove 16/16 passed, not 1/16.
"""
import json
import os
import sys

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    store_dir = os.environ["ASTRA_STORE_DIR"]

    from astra_sfs_store import SFSStore
    torch.npu.set_device(local)
    dist.init_process_group(backend="hccl", store=SFSStore(store_dir),
                            rank=rank, world_size=world)

    rec = {"rank": rank, "world": world, "local": local,
           "host": os.uname().nodename, "table": os.environ.get("RANK_TABLE_FILE")}

    t = torch.ones(8, dtype=torch.float32).npu()
    dist.all_reduce(t)
    rec["all_reduce_fp32_ok"] = bool(float(t[0]) == float(world))
    rec["all_reduce_fp32_sum"] = float(t[0])

    b = torch.ones(8, dtype=torch.bfloat16).npu()
    dist.all_reduce(b)
    rec["all_reduce_bf16_ok"] = bool(float(b[0]) == float(world))
    rec["all_reduce_bf16_sum"] = float(b[0])

    v = torch.tensor([float(rank) + 1.0], dtype=torch.float32).npu()
    dist.broadcast(v, src=0)
    rec["broadcast_ok"] = bool(float(v[0]) == 1.0)
    rec["broadcast_value"] = float(v[0])

    rec["ok"] = rec["all_reduce_fp32_ok"] and rec["all_reduce_bf16_ok"] and rec["broadcast_ok"]
    print("RANK_RESULT " + json.dumps(rec), flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
