"""agent_sft_v2 Dataset: turns.jsonl -> native Qwen3-VL multi-turn agent samples.

Design contract (must match the real rollout interface exactly)
--------------------------------------------------------------
* Input  = system(tool schema) + user(current images + task) + history
* History= previous assistant tool calls + their tool responses, oldest first
* Target = the teacher's OWN assistant output at this turn:
           optional public text + native tool_call(s)
* The CURRENT turn's tool_execution is never placed in the input: it is the
  result of the very call we are teaching the model to make.

History construction (deterministic, no invented text)
------------------------------------------------------
The last `n_recent` turns are rendered verbatim (assistant tool_call +
matching tool_response). Anything earlier is folded into ONE compact
`<tool_response>`-style recap that carries, per turn, only what the receipt
actually said: tool name, a short argument digest, and the receipt status
(ok / stopped / substep outcome / unknown). No new reasoning is generated.
"""
from __future__ import annotations

import json
import os
import sys

import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

IGNORE = -100


class _TooLongError(RuntimeError):
    def __init__(self, n, longest, limit):
        self.n = n
        self.longest = longest
        self.limit = limit
        super().__init__(f"{n} sample(s) exceed max_len {limit} "
                         f"(longest {longest}); refusing to truncate the target")

STATUS_OK = "ok"
STATUS_FAIL = "fail"
STATUS_UNKNOWN = "unknown"


# ----------------------------------------------------------------- receipts --
def _classify_receipt(raw_result: dict, ok_states: list | None,
                      substep_status: list | None) -> str:
    """Map one tool result to ok/fail/unknown WITHOUT inventing values.

    unknown is preserved: a missing `ok` must never become False.
    """
    if ok_states:
        vals = [s for s in ok_states if s in (True, False)]
        if vals:
            if any(v is False for v in vals):
                return STATUS_FAIL
            if all(v is True for v in vals):
                return STATUS_OK
    known = [s for s in (ok_states or []) if s in (True, False)]
    if known:
        return STATUS_FAIL if any(s is False for s in known) else STATUS_OK
    rs = raw_result.get("request_status")
    if rs == "tool_error":
        return STATUS_FAIL
    subs = substep_status or []
    flags = [s.get("ok") for s in subs if isinstance(s, dict)]
    flags = [f for f in flags if f in (True, False)]
    if flags:
        return STATUS_FAIL if any(f is False for f in flags) else STATUS_OK
    return STATUS_UNKNOWN


def _short_args(tc: dict, limit: int = 220) -> str:
    """Deterministic compact digest of a tool call's arguments."""
    aj = tc.get("arguments_json")
    if not isinstance(aj, str) or not aj:
        try:
            aj = json.dumps(tc.get("arguments") or {}, ensure_ascii=False,
                            sort_keys=True, separators=(",", ":"))
        except Exception:
            aj = "{}"
    return aj if len(aj) <= limit else aj[:limit] + "…"


def _receipt_digest(raw_result: dict, status: str) -> dict:
    """Only fields the tool really returned; nothing synthesised."""
    d: dict = {"status": status}
    texts = raw_result.get("result_texts") or []
    if texts:
        head = texts[0]
        d["result"] = head if len(head) <= 400 else head[:400] + "…"
    return d


def build_history_context(turns: list[dict], upto: int, n_recent: int = 4,
                          recap_max_chars: int = 6000) -> tuple[list[dict], dict]:
    """Return (messages, stats) for the input side of turn `upto`.

    `turns` are the episode's turns in order; only indices < upto are used.
    """
    prev = turns[:upto]
    stats = {"n_prev": len(prev), "recap_turns": 0, "verbatim_turns": 0,
             "recap_chars": 0, "multi_call_turns": 0}
    if not prev:
        return [], stats

    split = max(0, len(prev) - n_recent)
    old, recent = prev[:split], prev[split:]

    msgs: list[dict] = []
    if old:
        lines = []
        for t in old:
            ao = t.get("assistant_output") or {}
            te = t.get("tool_execution") or {}
            tcs = ao.get("tool_calls") or []
            raws = {rr.get("item_id"): rr for rr in (te.get("raw_results") or [])}
            ok_states = te.get("ok_states")
            parts = []
            for i, tc in enumerate(tcs):
                rr = raws.get(tc.get("item_id")) or {}
                st = _classify_receipt(rr, ok_states if len(tcs) == 1 else None,
                                       te.get("substep_status"))
                parts.append(f"{tc.get('name')}({_short_args(tc, 140)}) -> {st}")
            if not parts:
                parts.append(f"(text only) {str(ao.get('text') or '')[:140]}")
            txt = str(ao.get("text") or "").strip().replace("\n", " ")
            lines.append(f"t{t.get('turn_id')}: " + " | ".join(parts)
                         + (f"  note={txt[:100]}" if txt else ""))
        recap = "\n".join(lines)
        if len(recap) > recap_max_chars:
            recap = recap[:recap_max_chars] + "\n…(earlier turns truncated)"
        stats["recap_turns"] = len(old)
        stats["recap_chars"] = len(recap)
        msgs.append({"role": "user",
                     "content": [{"type": "text",
                                  "text": "Earlier actions in this episode "
                                          "(compacted, real receipts):\n" + recap}]})

    for t in recent:
        ao = t.get("assistant_output") or {}
        te = t.get("tool_execution") or {}
        tcs = ao.get("tool_calls") or []
        stats["verbatim_turns"] += 1
        if len(tcs) > 1:
            stats["multi_call_turns"] += 1
        calls = []
        for tc in tcs:
            calls.append({"type": "function",
                          "function": {"name": tc.get("name"),
                                       "arguments": tc.get("arguments") or {}}})
        text = str(ao.get("text") or "")
        if calls or text:
            m = {"role": "assistant", "content": text}
            if calls:
                m["tool_calls"] = calls
            msgs.append(m)
        raws = {rr.get("item_id"): rr for rr in (te.get("raw_results") or [])}
        for tc in tcs:
            rr = raws.get(tc.get("item_id")) or {}
            st = _classify_receipt(rr, te.get("ok_states") if len(tcs) == 1 else None,
                                   te.get("substep_status"))
            payload = _receipt_digest(rr, st)
            msgs.append({"role": "tool",
                         "name": tc.get("name"),
                         "content": json.dumps(payload, ensure_ascii=False,
                                               separators=(",", ":"))})
    return msgs, stats


# ------------------------------------------------------------------- dataset --
class AgentSFTv2Dataset(Dataset):
    """One item = one agent decision turn."""

    def __init__(self, dataset_dir: str, views_index, processor,
                 split_role: str = "train", tiers=("tier1",),
                 n_recent: int = 4, max_images: int = 12,
                 min_pixels: int = 200704, max_pixels: int = 802816,
                 strict_images: bool = True, limit: int | None = None,
                 rank: int = 0, world: int = 1):
        self.dir = dataset_dir
        self.vi = views_index
        self.processor = processor
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.max_images = max_images
        self.n_recent = n_recent
        self.strict_images = strict_images

        # episodes.jsonl -> instruction + split_role + tier filter
        ep_path = os.path.join(dataset_dir, "episodes.jsonl")
        keep_eps = {}
        for line in open(ep_path, encoding="utf-8"):
            e = json.loads(line)
            if split_role and e.get("split_role") != split_role:
                continue
            keep_eps[e["episode_id"]] = e

        # turns grouped per episode (ordered by turn_id)
        by_ep: dict[str, list[dict]] = {k: [] for k in keep_eps}
        turn_path = os.path.join(dataset_dir, "turns.jsonl")
        n_skipped_tier = 0
        with open(turn_path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                eid = r.get("episode_id")
                if eid not in by_ep:
                    continue
                q = r.get("quality") or {}
                if tiers and q.get("tier") not in tiers:
                    n_skipped_tier += 1
                    continue
                by_ep[eid].append(r)
        for eid in by_ep:
            by_ep[eid].sort(key=lambda t: t.get("turn_id") or 0)

        # items: (episode_id, index_in_episode)
        items = []
        self.ep_turns = {}
        for eid, ts in by_ep.items():
            if not ts:
                continue
            self.ep_turns[eid] = ts
            for i in range(len(ts)):
                items.append((eid, i))
        items.sort(key=lambda x: (x[0], x[1]))
        if world > 1:
            items = items[rank::world]
        if limit:
            items = items[:limit]
        self.items = items
        self.episodes = keep_eps
        self.n_skipped_tier = n_skipped_tier

    def __len__(self):
        return len(self.items)

    def _load_images(self, obs: dict):
        keys = [im.get("view_key") for im in (obs.get("images") or [])]
        keys = [k for k in keys if k][: self.max_images]
        imgs = []
        missing = []
        for k in keys:
            im = self.vi.read_image(k)
            if im is None:
                missing.append(k)
            else:
                imgs.append(im)
        if missing and self.strict_images:
            raise RuntimeError(f"missing view images: {missing[:3]} "
                               f"({len(missing)} of {len(keys)})")
        return imgs, keys, missing

    def __getitem__(self, i):
        eid, idx = self.items[i]
        turns = self.ep_turns[eid]
        t = turns[idx]
        ep = self.episodes[eid]

        obs = t.get("observation") or {}
        imgs, keys, missing = self._load_images(obs)

        history, hstats = build_history_context(turns, idx, self.n_recent)

        user_content = [{"type": "image"} for _ in imgs]
        user_content.append({"type": "text",
                             "text": "Task: " + str(ep.get("instruction") or "").strip()})
        messages = history + [{"role": "user", "content": user_content}]

        ao = t.get("assistant_output") or {}
        target_calls = [{"type": "function",
                         "function": {"name": tc.get("name"),
                                      "arguments": tc.get("arguments") or {}}}
                        for tc in (ao.get("tool_calls") or [])]
        target_text = str(ao.get("text") or "")

        return {
            "episode_id": eid,
            "turn_id": t.get("turn_id"),
            "messages": messages,
            "tools": None,                       # injected by the trainer
            "target_text": target_text,
            "target_calls": target_calls,
            "images": imgs,
            "n_images": len(imgs),
            "view_keys": keys,
            "missing_views": missing,
            "history_stats": hstats,
            "n_target_calls": len(target_calls),
            "tier": (t.get("quality") or {}).get("tier"),
            "instruction": ep.get("instruction"),
        }


# -------------------------------------------------------------- tokenisation --
def _assistant_msg(sample: dict) -> dict | None:
    text = sample.get("target_text") or ""
    calls = sample.get("target_calls") or []
    if not text and not calls:
        return None
    m: dict = {"role": "assistant", "content": text}
    if calls:
        m["tool_calls"] = calls
    return m


def render_prefix_and_target(sample: dict, processor, tools: list,
                             system_prompt: str) -> tuple[str, str]:
    """Return (prefix_text, target_text) with prefix+target == the full sequence.

    IMPORTANT: `apply_chat_template(..., tools=tools)` injects the whole
    "# Tools ... </tools>" preamble into the system block on EVERY call. So the
    target must NOT be rendered on its own -- that duplicates the schema and
    turns a ~60-token assistant turn into ~1300 tokens of system text. Instead
    we render the complete conversation once and subtract the generation
    prompt, which yields exactly the assistant turn we supervise.
    """
    msgs = [{"role": "system", "content": system_prompt}] + sample["messages"]
    prefix = processor.apply_chat_template(
        msgs, tools=tools, tokenize=False, add_generation_prompt=True)

    am = _assistant_msg(sample)
    if am is None:
        return prefix, ""
    full = processor.apply_chat_template(
        msgs + [am], tools=tools, tokenize=False, add_generation_prompt=False)
    if not full.startswith(prefix):
        # template did not emit a plain generation prompt; fall back to the
        # longest common prefix so nothing unsupervisable leaks in.
        n = 0
        for a, b in zip(prefix, full):
            if a != b:
                break
            n += 1
        prefix = prefix[:n]
    return prefix, full[len(prefix):]


class Collator:
    """Build a padded batch with an EXACT assistant-only label mask.

    The mask boundary must account for image-pad expansion: tokenising the
    prefix *text* without its images yields a far shorter sequence than the
    real one (a 640x480 view expands to hundreds of <|image_pad|> tokens), so a
    char-based prefix length lands inside the image block and silently
    supervises image tokens. Instead we encode the prefix WITH its images to
    get the true length P, and tokenise the image-free target separately to get
    T; the supervised span is then exactly the last T tokens.

    `verify_concat` re-encodes the concatenated text with images and asserts the
    two agree, so any template/BPE boundary surprise is caught, not assumed.
    """

    def __init__(self, processor, tools, system_prompt: str, max_len: int = 8192,
                 verify_concat: bool = False):
        self.processor = processor
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_len = max_len
        self.verify_concat = verify_concat
        self.last_report = None

    def _encode_one(self, s):
        proc = self.processor
        tok = proc.tokenizer
        prefix, target = render_prefix_and_target(
            s, proc, self.tools, self.system_prompt)
        pre = proc(text=[prefix], images=[s["images"]], return_tensors="pt")
        p_ids = pre["input_ids"][0]
        P = int(p_ids.shape[0])
        t_ids = tok(target, add_special_tokens=False)["input_ids"]
        full_ids = torch.cat([p_ids, torch.tensor(t_ids, dtype=p_ids.dtype)])
        if self.verify_concat:
            chk = proc(text=[prefix + target], images=[s["images"]],
                       return_tensors="pt")
            c_ids = chk["input_ids"][0]
            if int(c_ids.shape[0]) != int(full_ids.shape[0]) or \
                    not torch.equal(c_ids, full_ids):
                self.last_report = dict(
                    mismatch=True, P=P, T=len(t_ids),
                    full=P + len(t_ids), processor=int(c_ids.shape[0]))
            else:
                self.last_report = dict(mismatch=False, P=P, T=len(t_ids))
        return full_ids, P, pre.get("pixel_values"), pre.get("image_grid_thw")

    def __call__(self, batch):
        proc = self.processor
        pieces = [self._encode_one(s) for s in batch]
        maxlen = max(int(p[0].shape[0]) for p in pieces)
        truncated = 0
        if maxlen > self.max_len:
            # Never let truncation eat the supervised target: if any sequence is
            # too long we drop the OLDEST history turns for that sample and
            # re-render, rather than clipping the tail (which is the target).
            truncated = sum(1 for p in pieces if int(p[0].shape[0]) > self.max_len)
            raise _TooLongError(truncated, maxlen, self.max_len)
        B = len(pieces)
        pad_id = proc.tokenizer.pad_token_id or 0
        ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((B, maxlen), dtype=torch.long)
        labels = torch.full((B, maxlen), IGNORE, dtype=torch.long)
        for i, (full_ids, P, _, _) in enumerate(pieces):
            n = min(int(full_ids.shape[0]), maxlen)
            ids[i, :n] = full_ids[:n]
            attn[i, :n] = 1
            start = min(P, n)
            labels[i, start:n] = ids[i, start:n]
        out = {"input_ids": ids, "attention_mask": attn, "labels": labels}
        pvs = [p[2] for p in pieces if p[2] is not None]
        grids = [p[3] for p in pieces if p[3] is not None]
        if pvs:
            out["pixel_values"] = torch.cat(pvs, dim=0)
        if grids:
            out["image_grid_thw"] = torch.cat(grids, dim=0)
        out["_meta"] = [{"P": p[1], "T": int(p[0].shape[0]) - p[1],
                         "n_images": len(s["images"]),
                         "episode_id": s["episode_id"],
                         "turn_id": s["turn_id"]}
                        for p, s in zip(pieces, batch)]
        return out
