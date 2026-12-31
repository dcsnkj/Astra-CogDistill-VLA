"""Step-level dataset: 3-view RGB + instruction + history -> cognitive JSON + action JSON.

Every sample is built from what Astra actually had at that decision point:
  * frame index = the `steps_used` counter the tool reported, so the image is the
    observation the agent had just received (never a future frame),
  * history   = the previous tool calls in the same episode,
  * target    = the structured action the agent issued next.

Two modes:
  action_only : target text = action JSON only
  cognitive   : target text = cognitive JSON followed by the action JSON
"""
from __future__ import annotations
import json, os, random
import torch
from torch.utils.data import Dataset
from PIL import Image
import sys
sys.path.insert(0, os.path.dirname(__file__))
from video_utils import frame_at, n_frames

CAMS = ("head", "left_wrist", "right_wrist")

PHASES = ["perception","planning","approach","contact","manipulation",
          "transport","release","verification","recovery","complete"]
FAIL_TYPES = ["none","object_misidentification","spatial_geometric_error",
              "reachability_collision","grasp_contact_failure",
              "trajectory_execution_failure","task_sequencing_error",
              "tool_interface_error","visual_occlusion","other_unknown"]


def build_prompt(instruction: str, hist: list, mode: str) -> str:
    """THE single prompt used by training, evaluation and checkpoint verification."""
    hist_txt = " ; ".join(
        json.dumps({"cmd": h.get("command"), "args": h.get("args"),
                    "intent": h.get("intent")}, ensure_ascii=False, sort_keys=True)
        for h in hist) if hist else "(none)"
    head = f"Task: {instruction.strip()}\n" if instruction else ""
    base = (
        head
        + "Recent tool calls (oldest first): " + hist_txt + "\n"
        + 'Schema: {"arm":"L|R|B","command":"move_ee|move_delta|gripper|home|hold|move_joints",'
          '"args":{...},"intent":"obs|grasp|transfer|contact|retreat|place|manipulate"}\n'
    )
    if mode == "reasoning":
        return (base + 'First emit the cognitive JSON {"phase","failure_detected",'
                       '"failure_type","correction"}; when you have an explanation, '
                       'also include "observed","why","plan"; then emit the action JSON.\n')
    if mode == "cognitive":
        return (base + 'First emit the cognitive JSON {"phase","failure_detected",'
                       '"failure_type","correction"}, then the action JSON.\n')
    return base + "Emit exactly one action JSON for the next robot move.\n"


def action_to_json(a: dict) -> str:
    """Canonical compact action string the model must emit.

    Key order is FIXED and starts with `command`: generation is short, so the
    decisive field must come first or a truncated sample is unparseable.
    """
    if not a:
        return "{}"
    d = {"command": a.get("command"), "arm": a.get("arm"),
         "args": a.get("args") or {}, "intent": a.get("intent")}
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"))


def cognitive_to_json(c: dict, extra: dict | None = None) -> str:
    """Cognitive block.

    `extra` carries the *observed / why / plan* rationale fields that only exist
    when the teacher actually spoke at this step (reasoning mode). They MUST be
    serialised here: the previous version built them, merged them into `cog`,
    and then silently dropped them because this function only ever emitted the
    four fixed keys. That made the whole reasoning run a no-op (measured:
    0 / 20600 training targets contained "observed" or "why").
    """
    d = {"phase": c.get("phase"),
         "failure_detected": bool(c.get("failure_detected")),
         "failure_type": c.get("failure_type") or "none",
         "correction": (c.get("correction") or {}).get("command")}
    if extra:
        for k in ("observed", "why", "plan"):
            v = extra.get(k)
            if v:
                d[k] = v
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"))


class StepDataset(Dataset):
    def __init__(self, jsonl, video_root, val_ratio=0.05, is_val=False, seed=0,
                 mode="cognitive", n_history=3, img_size=336, max_len=1024,
                 allow_unparsed=False, cache_root=None, split_partition=None,
                 reason_manifest=None):
        rows = [json.loads(l) for l in open(jsonl)]
        # HARD data-isolation gate: without this the training set silently mixes
        # both halves and every reported number is contaminated.
        if split_partition:
            want = set(split_partition)
            rows = [r for r in rows if r.get("split") in want]
        rows = [r for r in rows if r["supervise"] and r["action"]]
        if not allow_unparsed:
            rows = [r for r in rows if r["action"].get("parsed")]
        # deterministic episode-level split so no episode leaks across val
        eps = sorted({r["episode_id"] for r in rows})
        rnd = random.Random(seed); rnd.shuffle(eps)
        nval = max(1, int(len(eps) * val_ratio))
        val_eps = set(eps[:nval])
        if is_val:
            rows = [r for r in rows if r["episode_id"] in val_eps]
        else:
            rows = [r for r in rows if r["episode_id"] not in val_eps]
        # Only keep episodes that actually have pixels available on disk — either
        # the 3-view mp4s (training box) or the pre-extracted JPEG cache
        # (evaluation bundle, which ships the cache but not the 11 GB of video).
        # A sample with zero usable frames cannot be scored and must not silently
        # become a text-only example (that would change the input distribution).
        #
        # This used to require the mp4s unconditionally, so a cache-only bundle
        # silently produced a 0-row dataset instead of evaluating anything.
        have = set()
        vroot = video_root
        for d in os.listdir(vroot) if os.path.isdir(vroot) else []:
            if all(os.path.exists(os.path.join(vroot, d, c + '.mp4')) for c in CAMS):
                have.add(d)
        if cache_root and os.path.isdir(cache_root):
            for d in os.listdir(cache_root):
                if d in have:
                    continue
                cd = os.path.join(cache_root, d)
                if os.path.isdir(cd) and any(f.endswith("_head.jpg") for f in os.listdir(cd)):
                    have.add(d)
        rows = [r for r in rows if r['episode_id'] in have]
        if not rows:
            raise RuntimeError(
                f"StepDataset found 0 usable samples for split={split_partition}. "
                f"Neither the 3-view videos under '{video_root}' nor a JPEG frame "
                f"cache under '{cache_root}' is present. Did you skip the "
                f"`tar -xf data/frame_cache_partB.tar -C data/` step?")
        self.rows = rows
        self.video_root = video_root
        self.cache_root = cache_root
        self._instr = {r["episode_id"]: r.get("instruction") or "" for r in rows}
        # sparse reasoning labels: only steps where the teacher actually spoke
        self._reason = {}
        if reason_manifest:
            rp = reason_manifest if os.path.isabs(reason_manifest) \
                 else os.path.join(os.path.dirname(os.path.dirname(
                     os.path.abspath(__file__))), reason_manifest)
            if os.path.exists(rp):
                for line in open(rp):
                    d = json.loads(line)
                    self._reason[(d["episode_id"], d["step"])] = d
        # Keep only the labels that belong to episodes actually present in this
        # partition, so `len(_reason)` is an honest count for the split being
        # used (it used to report all 8,778 records even for a Part-A-only set)
        # and a held-out label can never be reached by key collision.
        if self._reason:
            keep_eps = {r["episode_id"] for r in self.rows}
            self._reason = {k: v for k, v in self._reason.items()
                            if k[0] in keep_eps}
        self.mode = mode
        self.n_history = n_history
        self.img_size = img_size
        self.max_len = max_len
        self._nf = {}

    def _frames(self, ep, idx):
        # prefer the pre-extracted JPEG cache: decoding mp4 with ffmpeg at every
        # step saturates the CPU and starves the NPU.
        if self.cache_root:
            k = int(idx) if idx is not None else 0
            d = os.path.join(self.cache_root, ep)
            if os.path.isdir(d):
                avail = sorted({int(f.split("_", 1)[0]) for f in os.listdir(d)
                                if f.endswith("_head.jpg") and f.split("_", 1)[0].isdigit()})
                if avail:
                    # nearest cached frame to the requested step index
                    kk = min(avail, key=lambda a: abs(a - k))
                    cached = [os.path.join(d, f"{kk}_{c}.jpg") for c in CAMS]
                    if all(os.path.exists(p) for p in cached):
                        try:
                            return [Image.open(p).convert("RGB") for p in cached]
                        except Exception:
                            pass
        out = []
        for c in CAMS:
            p = os.path.join(self.video_root, ep, c + ".mp4")
            if not os.path.exists(p):
                out.append(None); continue
            if p not in self._nf:
                self._nf[p] = n_frames(p)
            n = self._nf[p]
            k = min(max(0, int(idx)), max(0, n - 1)) if n else 0
            try:
                out.append(frame_at(p, k, size=(self.img_size, self.img_size)))
            except Exception:
                out.append(None)
        return out

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ep = r["episode_id"]
        fidx = r.get("frame_index")
        if fidx is None:
            fidx = r.get("history_actions") and 0 or 0
        imgs = self._frames(ep, fidx)
        hist = r.get("history_actions") or []
        hist = hist[-self.n_history:]
        hist_txt = " ; ".join(
            json.dumps({"cmd": h.get("command"), "args": h.get("args"),
                        "intent": h.get("intent")}, ensure_ascii=False, sort_keys=True)
            for h in hist) if hist else "(none)"

        prompt = build_prompt(self._instr.get(ep) or "", hist, self.mode)

        act = action_to_json(r["action"])
        rs = self._reason.get((ep, r.get("step"))) if self._reason else None

        if self.mode == "reasoning":
            # reasoning mode: cognitive block + (when the teacher actually spoke)
            # a short "why" block + the action. Steps with no message keep the
            # cognitive+action part only, so no rationale is ever invented.
            extra = {}
            if rs:
                if rs.get("observation_evidence"):
                    extra["observed"] = rs["observation_evidence"]
                if rs.get("diagnosis"):
                    extra["why"] = rs["diagnosis"]
                if rs.get("intent"):
                    extra["plan"] = rs["intent"]
            tgt = cognitive_to_json(r["cognition"], extra) + "\n" + act
        elif self.mode == "cognitive":
            tgt = cognitive_to_json(r["cognition"]) + "\n" + act
        else:
            tgt = act

        # The prompt must be IDENTICAL at train and inference time, otherwise the
        # adapter learns a distribution it will never see when deployed.
        # NOTE: this rebuild used to hard-code a cognitive-vs-else branch, so in
        # reasoning mode the prompt silently fell back to the action-only text
        # while the target still carried the reasoning block. Delegate to the one
        # canonical builder used by evaluate.py / verify_ckpt.py.
        prompt = build_prompt(self._instr.get(ep) or "", hist, self.mode)
        return {"images": imgs, "prompt": prompt, "target": tgt,
                "episode_id": ep, "step": r["step"], "instruction": r.get("instruction")}


def collate(batch, processor, max_len=1024):
    texts, imgs_all = [], []
    for b in batch:
        imgs = [im for im in b["images"] if im is not None]
        imgs_all.append(imgs)
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": b["prompt"]}]
        msgs = [{"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": b["target"]}]}]
        texts.append(processor.apply_chat_template(msgs, tokenize=False))
    enc = processor(text=texts, images=imgs_all, return_tensors="pt",
                    padding=True, truncation=True, max_length=max_len,
                    return_assistant_tokens_mask=True)
    return enc
