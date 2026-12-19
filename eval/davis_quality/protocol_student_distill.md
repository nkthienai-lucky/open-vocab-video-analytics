# Protocol: ViLD-style distillation of the CPU edge student

Written and committed before any teacher dump, target file, training run or evaluation run of this
phase (written on `origin/main` `78e9bf4`). The decision rule is
[selection_rule_student_distill.json](./selection_rule_student_distill.json); the held-out name
split is [split_unseen_names.json](./split_unseen_names.json) (seeded draw from LVIS metadata, no
model involved). Negative results are reported as plainly as positive ones.

## Why

STATUS 2.13: the `512` student was `-0.036` behind B on dev Recall* (lower bound `-0.092`) and
scored `0.060` against `0.357` mean AP50 on LVIS names it never saw. An earlier
diagnostic (its code and artifact are not kept in this repository; the figures here are not backed by one) found both halves broken: class-agnostic recall of unseen
objects `0.362` vs `0.674` for OWL-ViT (the D-FINE two-stage selector takes the best of the
*prompts* as its objectness), and the true name ranked first among ~1200 names for `0.083` of
matched unseen objects vs `0.673`.

## Changes under test (all of them are in the arm; ablation optional)

1. Teacher: OWL-ViT v1 base/32 at 768 on GPU, the baseline model, so its per-patch image-side class
   embeddings and box predictions are in the text space of the runtime text encoder.
2. All targets carry the teacher's region embedding; matched student queries are trained to match it
   by cosine loss (ViLD-style), for human boxes and for teacher proposals alike.
3. Teacher proposals: the top-100 class-agnostic boxes by objectness (max over training names only).
4. The encoder query selector is a learned class-agnostic objectness logit, independent of prompts.
5. Vocabulary: 80 COCO + 133 earlier names + the remaining LVIS categories that are not held out +
   67 stuff names = 1189 names; 100 LVIS categories held out entirely.

## Order of work

pre-registration (this commit) -> teacher dump (GPU, cached) -> targets -> sanity run -> training
(background, checkpointed, resumable) -> export -> interleaved latency and paced throughput vs B ->
dev accuracy and U1 (selection half) of every arm vs B -> selection -> freeze commit -> test,
confirmation half and unseen-12, once for B (where missing) and the chosen arm -> STATUS 2.18.

## Timing hygiene

GPU: `nvidia-smi` idle (0 %, no compute process) before any timed run; `gpu_idle` recorded. CPU:
load average below 1.0 before a timed run, nothing else heavy running, `max-load` check of
`eval/bench_cpu_edge_speed.py`.
