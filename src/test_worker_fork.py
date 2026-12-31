"""Verify DataLoader worker-fork safety of the tar index + collator.

Runs a 2-worker DataLoader over real samples. Before the fork fix this either
raised 'SQLite objects created in a thread can only be used in that same thread'
style errors or returned corrupted reads from a shared file offset.
"""
import json, os, sys, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from torch.utils.data import DataLoader
from agent_sft_v2_dataset import AgentSFTv2Dataset, Collator
from agent_sft_v2_view_index import ViewIndex
from agent_sft_v2_train import SYSTEM_PROMPT, load_interface_tools

P = "/path/to/workspace/Astra-CogDistill-VLA"


def main():
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(os.path.join(P, "models/Qwen3-VL-4B-Instruct"),
                                         local_files_only=True)
    tools = load_interface_tools(os.path.join(P, "data/raw/interface.json"))
    vi = ViewIndex(os.path.join(P, "data/agent_sft_v2_A/view_tar_index.sqlite"),
                   os.path.join(P, "data/raw/views"))
    ds = AgentSFTv2Dataset(os.path.join(P, "data/agent_sft_v2_A"), vi, proc,
                           split_role="train", tiers=("tier1",), limit=24)
    coll = Collator(proc, tools, SYSTEM_PROMPT, verify_concat=True)
    dl = DataLoader(ds, batch_size=2, shuffle=False, num_workers=2,
                    collate_fn=coll, persistent_workers=False)
    n = 0
    for i, b in enumerate(dl):
        sup = int((b["labels"] != -100).sum())
        imgs = int(b.get("image_grid_thw").shape[0]) if "image_grid_thw" in b else 0
        print(f"batch {i}: shape={tuple(b['input_ids'].shape)} supervised={sup} "
              f"images={imgs} concat_mismatch={(coll.last_report or {}).get('mismatch')}")
        n += 1
    print("WORKER_FORK_OK batches=", n)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("WORKER_FORK_FAIL")
        sys.exit(1)
