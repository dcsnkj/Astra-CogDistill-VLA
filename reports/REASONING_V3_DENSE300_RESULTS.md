# Reasoning R-v3 Dense300 Results

Date: 2026-11-15

## Label repair
Created `data/manifests/reasoning_v3.jsonl` by decomposing public teacher messages into distinct observation, cause/purpose, and plan spans. Samples without three non-empty, distinct spans were excluded. This is a rule-based decomposition of public messages, not hidden teacher CoT. `why` can represent either an explicit cause or purpose clause.

- 1,423 triplets total: Part A 730, Part B 693.
- After Part A/video/action/validation filtering: 411 training samples.
- Part B remained held out.

## Training
Qwen3-VL-4B-Instruct + LoRA (252 modules); batch 4, accumulation 4; 20 epochs, max 300 optimizer steps; LR 5e-5; action loss 1.0, reasoning/cognitive block 2.0.
- Completed 300/300 steps; elapsed 1,671.1s; final loss 0.11077.
- Adapter: `checkpoints/qwen35_astra_reasoning_v3_dense300/final/adapter_model.safetensors`.

## Same Part B cohort: 50 samples, 50 episodes, 29 tasks, 30 layouts
| Metric | R-v2 | R-v3 Dense300 |
|---|---:|---:|
| JSON/action parse rate | 1.00 | 1.00 |
| Action command accuracy | 0.54 | 0.26 |
| Phase accuracy | 0.58 | 0.30 |
| Failure F1 | 0.7179 | 0.6222 |
| observed/why/plan all non-empty | 50/50 | 50/50 |
| all three fields pairwise distinct | 0/50 | 50/50 |

Exact paired McNemar tests:
- Action command: R-v2-only correct 16, R-v3-only correct 2, p=0.00131.
- Phase: R-v2-only correct 18, R-v3-only correct 4, p=0.00434.

## Content matching
Token F1 against held-out teacher labels:

| Field | R-v2 | R-v3 | R-v3 exact match |
|---|---:|---:|---:|
| observed | 0.246 | 0.274 | 0/50 |
| why | 0.198 | 0.195 | 1/50 |
| plan | 0.211 | 0.322 | 1/50 |

R-v2 emitted three non-empty fields under the strict prompt, but its three fields were identical for all 50 samples. R-v3 separated the fields in all 50 samples and improved plan matching, with a small observed improvement. `why` matching did not improve, and exact match remained very low.

## Conclusion
R-v3 is a partial success, not complete reasoning distillation:
1. The copied `why=observed` labels were repaired.
2. The model now emits three distinct non-empty fields on 50/50 held-out examples.
3. Content matching remains weak, especially for `why`.
4. Training only on 411 dense reasoning examples significantly damaged action and phase performance.

A better next version should mix the full Part A action/cognitive data with oversampled triplet-labeled examples, and mask reasoning loss on samples without real explanation labels. Do not treat R-v3 as a replacement for R-v2.

## Files
- Manifest: `data/manifests/reasoning_v3.jsonl`
- Training log: `checkpoints/qwen35_astra_reasoning_v3_dense300/train.log`
- Run summary: `checkpoints/qwen35_astra_reasoning_v3_dense300/run_summary.json`
- R-v2 same-cohort result: `reports/evalB_r_v2_on_v3cohort.json`
- R-v3 result: `reports/evalB_r_v3_dense300_reasoning50.json`
- Predictions: corresponding `*_preds.json` files.
