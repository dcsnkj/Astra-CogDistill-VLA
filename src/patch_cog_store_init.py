"""Add the cross-instance store-based dist init to the cog trainer.

Only the process-group bootstrap changes. LoRA, data, loss, optimizer, scheduler
and checkpoint code are untouched, so the already-passing 8-card behaviour is
preserved when ASTRA_STORE_DIR is unset.
"""
import pathlib
import sys

P = pathlib.Path(sys.argv[1])
src = P.read_text()

OLD = '''    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group(backend="hccl")
        torch.npu.set_device(local)
'''

NEW = '''    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        store_dir = os.environ.get("ASTRA_STORE_DIR")
        if store_dir:
            # Cross-instance 2x8: host TCP between the two notebooks is blocked,
            # so ranks are addressed through a file Store on the shared SFS and
            # HCCL builds its domain from the static RANK_TABLE_FILE. The Store
            # carries only rendezvous keys -- gradients still go over NPU HCCL.
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from astra_sfs_store import SFSStore
            dist.init_process_group(backend="hccl", store=SFSStore(store_dir),
                                    rank=rank, world_size=world)
            log0(f"[dist] cross-instance store rendezvous rank={rank} world={world}")
        else:
            dist.init_process_group(backend="hccl")
        torch.npu.set_device(local)
'''

if OLD not in src:
    print("PATCH FAILED: init block not found verbatim")
    raise SystemExit(2)

src = src.replace(OLD, NEW, 1)

if "\nimport sys" not in src:
    src = src.replace("\nimport os\n", "\nimport os\nimport sys\n", 1)

P.write_text(src)
print("PATCH OK:", P)
print("--- new block ---")
i = src.find("store_dir = os.environ.get")
print(src[i - 120:i + 900])
