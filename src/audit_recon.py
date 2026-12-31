# Phase-1 reconciliation for Astra-CogDistill-VLA v2 dataset build.
# Sources of truth:
#   aap shards  : agent_fastwam_recovery_6h/data_probe/aap/shards/*.parquet (2100 official rows)
#   split       : agent_fastwam_recovery_6h/splits/robodojo_split.parquet (A/B halves of 2098)
#   raw traces  : Astra-CogDistill-VLA/data/raw/traces/*.jsonl.gz (2106 event streams)
#   old manifest: data/manifests/steps_all.jsonl
import glob, gzip, json, os, sys, collections
import pandas as pd

AAP = "/path/to/workspace/agent_fastwam_recovery_6h/data_probe/aap/shards"
SPL = "/path/to/workspace/agent_fastwam_recovery_6h/splits/robodojo_split.parquet"
TRACES = "/path/to/workspace/Astra-CogDistill-VLA/data/raw/traces"
MANI = "/path/to/workspace/Astra-CogDistill-VLA/data/manifests"

print("== load aap shards (identity columns only)")
df = pd.concat([pd.read_parquet(f, columns=["episode_id","task","category","outcome","score",
                                            "tools","agent_messages","traces","instruction"])
                for f in sorted(glob.glob(os.path.join(AAP, "*.parquet")))], ignore_index=True)
print("aap rows:", len(df), "unique:", df.episode_id.nunique())

split = pd.read_parquet(SPL)
smap = dict(zip(split.episode_id, split.split))
print("split rows:", len(split), dict(split.split.value_counts()))
print("dropped-by-split (in aap but no split):", sorted(set(df.episode_id) - set(smap))[:10])

A = df[df.episode_id.isin([e for e, s in smap.items() if s == "A"])]
print("A episodes:", len(A))
print("A outcome:", dict(A.outcome.value_counts()))

def as_list(x):
    if x is None:
        return []
    try:
        return list(x)
    except TypeError:
        return []

# tool stats from the official table's traces[] column
tr = A["traces"]
tool_cnt = collections.Counter()
ok_cnt = collections.Counter()
kinds = collections.Counter()
img_keys_launch = img_keys_result = 0
for lst in tr:
    for el in lst:
        k = el.get("kind")
        kinds[k] += 1
        if k == "tool_call":
            tool_cnt[el.get("tool")] += 1
            ok = el.get("ok")
            ok_cnt["true" if ok is True else "false" if ok is False else "null"] += 1
            img_keys_result += len(as_list(el.get("image_keys")))
        elif k == "launch":
            img_keys_launch += len(as_list(el.get("image_keys")))
        elif k == "message":
            pass
print("A trace element kinds:", dict(kinds))
print("A tool_call by tool:", dict(tool_cnt))
print("A tool ok:", dict(ok_cnt))
print("A image_keys launch/result:", img_keys_launch, img_keys_result)

# raw trace files
trace_files = {os.path.basename(f)[:-9]: f for f in glob.glob(os.path.join(TRACES, "*.jsonl.gz"))}
print("raw trace files:", len(trace_files))
a_ids = set(A.episode_id)
missing_trace = sorted(e for e in a_ids if e not in trace_files)
print("A missing raw trace file:", missing_trace)

# quick event-count ground truth over A traces
ev = collections.Counter()
parse_fail = []
ep_toolcalls = {}
ep_msgs = {}
for e in sorted(a_ids & set(trace_files)):
    try:
        with gzip.open(trace_files[e], "rt", encoding="utf-8") as fh:
            tc = 0; msg = 0
            for line in fh:
                r = json.loads(line)
                ev[r.get("type")] += 1
                it = r.get("item") or {}
                if it.get("type") == "mcp_tool_call":
                    tc += 1
                elif it.get("type") == "agent_message":
                    msg += 1
            ep_toolcalls[e] = tc; ep_msgs[e] = msg
    except Exception as ex:
        parse_fail.append((e, str(ex)[:80]))
print("A raw event types:", dict(ev))
print("A raw parse_fail:", len(parse_fail), parse_fail[:3])

# old manifest coverage
man_tools = collections.Counter()
man_eps = set(); man_rows = 0; man_sup = 0; man_act = 0
with open(os.path.join(MANI, "steps_all.jsonl")) as fh:
    for line in fh:
        r = json.loads(line)
        man_rows += 1
        man_eps.add(r["episode_id"])
        man_tools[r.get("tool")] += 1
        if r.get("supervise"): man_sup += 1
        if r.get("action"): man_act += 1
print("old manifest rows:", man_rows, "episodes:", len(man_eps))
print("old manifest tool counts:", dict(man_tools))
print("old manifest supervise:", man_sup, "with action:", man_act)
print("A episodes missing from old manifest:", len(a_ids - man_eps), sorted(a_ids - man_eps)[:8])
print("old manifest episodes not in A:", len(man_eps - a_ids))
