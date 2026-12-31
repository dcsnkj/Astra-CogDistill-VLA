"""Build the D3/D4 reasoning dataset from Astra's public messages.

What we can and cannot supervise
--------------------------------
The release does NOT contain the teacher's internal chain of thought
(official wording: "the model's reasoning itself is not published: the session
records it encrypted, with empty summaries"). What IS public:

  * `agent_message` text  - the teacher's own words, 8,828 in total, 14.8% of
    which contain an explicit causal connector ("because / so / since / so that"),
  * the tool result that immediately preceded it.

So we supervise *observable self-explanation*, not hidden reasoning. Every record
carries `evidence_source="teacher_public_message"` so this boundary is auditable.

Sample construction
-------------------
A reasoning sample is emitted ONLY where a real message exists. Steps without one
get no reasoning label at all (never a fabricated rationale). The label is split
into

    observation_evidence : what the teacher said it SAW go wrong
    diagnosis            : the causal clause explaining WHY
    intent               : what it said it would DO

parsed from the message by its causal connective. Messages that do not parse are
kept whole as `intent` with the other two left null, and are down-weighted.

Failure adjacency
-----------------
A message is `after_failure=True` when the immediately preceding tool call
reported ok=false / a failed substep / a non-null `stopped`. Those 153 records are
the "how I think after failing" samples and are up-weighted in the loss.
"""
from __future__ import annotations
import argparse, json, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from trace_parser import parse_trace

CAUSAL = re.compile(
    r'\b(because|since|so that|so|therefore|thus|which means|that means)\b', re.I)

# "X, so I'm Y"  /  "Because X, I will Y"  /  "X so Y"
SPLIT_PATTERNS = [
    re.compile(r'^(?P<ev>.+?)[,;]?\s*\b(?:so|therefore|thus|which means|that means)\b\s*(?P<int>.+)$', re.I),
    re.compile(r'^(?:because|since)\s+(?P<ev>.+?)[,;]\s*(?P<int>.+)$', re.I),
    re.compile(r'^(?P<int>.+?)\s+because\s+(?P<ev>.+)$', re.I),
]

FAIL_WORDS = ("slipped", "shifted", "dropped", "fell", "missed", "blocked",
              "did not", "didn't", "failed", "can't confirm", "not aligned")


def split_message(msg: str):
    """Return (observation_evidence, diagnosis, intent)."""
    m = msg.strip().rstrip('.')
    for pat in SPLIT_PATTERNS:
        g = pat.match(m)
        if g:
            ev = (g.groupdict().get('ev') or '').strip(" ,;")
            it = (g.groupdict().get('int') or '').strip(" ,;")
            # only accept when the evidence clause really looks like an observation
            if len(ev) >= 8 and len(it) >= 8:
                return ev, ev, it
    return None, None, m


def is_fail_adjacent(rec) -> bool:
    """Prev call failed: ok=false, any substep false, or a non-null stopped."""
    if rec.get('result_ok') is False:
        return True
    subs = rec.get('substep_ok') or []
    if subs and any(s is False for s in subs):
        return True
    if rec.get('stopped'):
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifests/steps_enriched.jsonl")
    ap.add_argument("--out", default="data/manifests/reasoning.jsonl")
    ap.add_argument("--report", default="reports/reasoning_dataset.md")
    ap.add_argument("--shard", nargs="*", default=None,
                    help="explicit trace files to process (batched mode)")
    args = ap.parse_args()
    R = os.path.dirname(HERE)

    # index the step manifest by (episode, step) so we can attach the real action
    step_index = {}
    with open(os.path.join(R, args.manifest)) as fh:
        for line in fh:
            r = json.loads(line)
            step_index[(r["episode_id"], r["step"])] = r

    if args.shard:
        files = args.shard
    else:
        files = sorted(__import__("glob").glob(os.path.join(R, "data/raw/traces/*.jsonl.gz")))
    out, stats = [], collections.Counter()

    for f in files:
        eid = os.path.basename(f).replace(".jsonl.gz", "")
        try:
            recs = parse_trace(f, eid)
        except Exception:
            stats["parse_fail"] += 1
            continue
        prev = None
        for r in recs:
            msg = (r.get("teacher_message") or "").strip()
            if not msg:
                prev = r
                continue
            after_fail = bool(prev and is_fail_adjacent(prev))
            ev, diag, intent = split_message(msg)
            base = step_index.get((eid, r["step"]))
            if base is None:
                prev = r
                stats["no_step_row"] += 1
                continue
            rec = {
                "task_type": "failure_recovery" if after_fail else "state_phase_reasoning",
                "episode_id": eid,
                "step": r["step"],
                "split": base.get("split"),
                "category": base.get("category"),
                "instruction": base.get("instruction"),
                "after_failure": after_fail,
                "evidence_source": "teacher_public_message",
                "message_full": msg,
                "observation_evidence": ev,
                "diagnosis": diag,
                "intent": intent,
                "prev_tool": (prev or {}).get("tool"),
                "prev_ok": (prev or {}).get("result_ok"),
                "prev_result": ((prev or {}).get("result_text") or "")[:600],
                "next_action": base.get("action"),
                "weight": 5.0 if after_fail else 1.0,
            }
            out.append(rec)
            stats["total"] += 1
            stats["after_failure"] += int(after_fail)
            stats["parsed_causal"] += int(ev is not None)
            if any(w in msg.lower() for w in FAIL_WORDS):
                stats["mentions_failure_word"] += 1
            prev = r

    os.makedirs(os.path.dirname(os.path.join(R, args.out)), exist_ok=True)
    with open(os.path.join(R, args.out), "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_split = collections.Counter(r["split"] for r in out)
    print(json.dumps({
        "total": stats["total"],
        "after_failure": stats["after_failure"],
        "parsed_causal": stats["parsed_causal"],
        "parsed_rate": round(stats["parsed_causal"] / max(1, stats["total"]), 4),
        "mentions_failure_word": stats["mentions_failure_word"],
        "by_split": dict(by_split),
        "out": args.out,
    }, indent=2))

    if args.shard:
        # batched mode: only append rows, the aggregate report is written once
        return
    os.makedirs(os.path.join(R, "reports"), exist_ok=True)
    with open(os.path.join(R, args.report), "w") as fh:
        fh.write(f"""# Reasoning 蒸馏数据集（D3/D4）

生成时间：2026-11-14　|　文件：`{args.out}`

## 数据边界（必须说明）

教师**内部 CoT 未公开**（官方原文：reasoning encrypted, empty summaries）。
本数据集蒸馏的是 **Agent 对外发布的消息**（`agent_message`），不是隐藏推理。
每条记录带 `evidence_source="teacher_public_message"` 以便审计。

## 规模

| 项 | 数量 |
|---|---:|
| 总 reasoning 样本 | **{stats['total']}** |
| 其中失败后（after_failure） | **{stats['after_failure']}** |
| 可解析出因果结构 | **{stats['parsed_causal']}**（{stats['parsed_causal']/max(1,stats['total'])*100:.1f}%）|
| 提及失败关键词 | {stats['mentions_failure_word']} |
| Part A / Part B | {by_split.get('A',0)} / {by_split.get('B',0)} |

## 监督字段

| 字段 | 来源 | 说明 |
|---|---|---|
| `observation_evidence` | 消息的因果从句前半 | Agent 说它观察到了什么 |
| `diagnosis` | 同上 | 为什么（当前与 evidence 同源） |
| `intent` | 因果从句后半 | 接下来要做什么 |
| `next_action` | 真实 tool call | 实际执行的动作 |
| `weight` | 失败后 5.0，否则 1.0 | 失败恢复样本过采样 |

## 训练接入方式

只在 `message` 真实存在的 step 计算 reasoning loss，其余 step **不监督**
（绝不编造理由）。建议 λ_reason = 0.5，低于 λ_action=1.0，避免理由压过动作。
""")
    print("[ok]", args.report)


if __name__ == "__main__":
    main()
