# Protocol: closing the "not measured" list of the new `for_open_vocab` default

Written and committed **before anything below was run** (branch `feat/measure-new-default`, from
`origin/main` `61e7d72`). Report-only: nothing here selects, tunes or changes a default, there is
no pass/fail rule, and every number is reported whichever way it points. STATUS section 2.15 ends
with a "Not measured" list; this closes four of its items. Arms:

* **default** = `PipelineConfig.for_open_vocab` (objectness recovery + vocabulary competition +
  three-hit confirmation), `--profile default`.
* **classic** = `PipelineConfig.for_open_vocab_classic`, `--profile classic`.

Data: the DAVIS-2017 dev split of `split_recall.json` (50 videos, 3362 frames) for everything
except item 1 (four val clips) and item 2 (see below). The 28 held-out test videos are **not
used**. No threshold, margin, scope, pool or prompt is tuned: all prompt sets are fixed in
`eval/davis_quality/new_default_gap_prompts.json` (built by `eval/build_gap_prompts.py`, no model
involved), and were chosen from the task description and the class list, not from any detection.
GPU: one job at a time, exclusive. Before and after every timed run `nvidia-smi` must show `0 %`
utilisation and no compute process other than the benchmark; a timed run that does not is
discarded and repeated, and `gpu_idle` is recorded in its artifact.

## Item 1: multi-stream paced throughput (artifacts `docs/benchmarks/new_default_gaps_paced_*.json`)

Harness: `eval/bench_wave9b_multistream.py --paced-fps 30 --detector owlv2`, the paced harness of
section 2.8 / 2.16 (4 DAVIS clips `car-shadow`, `cows`, `bus`, `horsejump-high`, 600 frames each at
30 fps, 1-slot drop-oldest capture, OWLv2 TensorRT FP16 `B=1`, SigLIP 2 TensorRT, keyframe interval
5, prompts `a car, a cow, a bus, a horse, a person`). Changes to the harness (code only, made
before any run): `--profile {default,classic}` picks the `PipelineConfig` factory (it was
hard-wired to classic); the new default's `enable_objectness()` / `enable_vocab_competition()` are
called on the adapter before the warm-up so that the pool encode is not inside the timed window
(cold start is section 2.15 and is not redone); per-call `ground()` / `ground_batch()` wall time
of the adapter is recorded (p50 / p95) next to the detection age; the 1-minute load average is
recorded. Modes `sync_b1` and `async_b1` (the two the 2.16 rule used).

Protocol: `3` rounds; in each round for each mode both arms run, one process per run, arm order
alternating between rounds (default first, classic first, default first), so the arms are
interleaved. Reported per arm and mode: median over the `3` runs and the individual runs of frames
processed of `2400` offered, frames dropped, fresh-detection Hz, detection age p50 / p95, ground
call p50 / p95, class-agnostic box recall in real time (informational), device-wide VRAM peak
(NVML, `50 ms` sampling, the harness's own). No significance test: `3` runs per arm, so the
spread is shown instead of a CI. If more than one run of an arm is discarded for a busy GPU or
CPU contention (load average above `4` at start), it is reported as such.

## Item 2: first-alert latency and cold start

Already measured in section 2.15 (`vocab_competition_alerts_dev.json`,
`vocab_competition_coldstart.json`). **Not redone.**

## Item 3: retrieval with the new index (artifacts `docs/benchmarks/new_default_gaps_retrieval_*.json`)

Existing harness and metric, unchanged: `eval/bench_davis_retrieval.py`, which pushes the `30`
DAVIS val videos through `HotPathPipeline` (sync grounding, Re-ID on, SigLIP 2 embeddings, the
15-prompt index vocabulary) into one `SemanticVideoIndex` and runs the committed queries
(`retrieval_queries.json`), scoring video R@1/5 and moment R@1/5 and moment MRR
(`moment_retrieval.POSITIVE_METRICS`; a moment hit is the right video and IoU >= 0.3 with the
target object's box) plus the no-confident-match false-accept rate and AUROC. Two index builds,
`--profile default` and `--profile classic`, both scored on the **`dev` queries** with the
threshold chosen on them (false-accept <= 0.10) and then on the **`test` queries** with the dev
threshold of the same arm frozen (`--threshold-from`). Note what this is: the 30 val videos are all
inside the 50-video recall dev split, so none of this is held-out video data; "test" here is the
second half of the query list, not the 28 test videos. Paired comparison with
`eval/compare_davis_quality.py` (95 % percentile bootstrap, 10000 resamples of query groups
sharing a target-video set). No other retrieval metric is invented.

Ranking integrity check (new script `eval/check_retrieval_rank_independence.py`): on the default
arm's index, every query is ranked, then the stored `conf` of all observations is overwritten with
a constant, the `recovered` flag is cleared, and separately flipped, in a copy of the database; the
index is reopened and the same queries are ranked again. Reported: number of queries whose ranked
uid list changes (expected `0` if ranking only reads embeddings and label text), the share of
stored observations with `recovered = 1`, and the share of top-50 results that are recovered.

## Item 4: harder prompts, dev, class-agnostic IoU 0.5 (artifacts `docs/benchmarks/new_default_gaps_prompts_*.json`)

Harness: `eval.bench_davis_tracking --split dev --split-file eval/davis_quality/split_recall.json
--lags 0 --vocabulary-json <set>` for each arm; deltas with `eval/compare_davis_quality.py`
(paired bootstrap over the 50 videos). Same metrics as section 2.15 (recall, precision, F1,
false-positive boxes / frame, ID switches / 1k GT, MOTA). The matching is class-agnostic (an
emitted box counts if it overlaps any annotated object at IoU 0.5, whatever its label) and DAVIS
annotates foreground objects only, so **precision is a lower bound** and recall is of the
annotated objects, not of the prompts. The same prompt set is applied to every video, as in the
existing protocol. Sets (all in the prompts JSON):

* `hypernym3`: `a person`, `an animal`, `a vehicle` (DAVIS annotates their hyponyms).
* `attr8` and its control `attr_plain8` (the same nouns without colours): `a red car`,
  `a white van`, `a black dog`, `a brown horse`, `a person wearing a red shirt`, `a blue bicycle`,
  `a black and white cow`, `a yellow motorcycle`. The colours are not matched to the videos, so
  recall will be low for both arms; the comparison is between arms, and against the plain control.
* `lvis64`: the 15 DAVIS prompts plus 49 LVIS names (`random.Random(0)`, excluding names related to
  the 15 by the repo's own name exclusion), listed in the JSON.
* `vi3`: `xe máy`, `con chó`, `người`, and its English control `en3`: `a motorcycle`, `a dog`,
  `a person`.

Absent-class false tracks (`eval/bench_davis_absent_prompts.py`, dev split of
`split_recall.json`, configs `classic` and `default`, re-measured on this code): (a) the standard
10 absent prompts; (b) the same 10 classes in Vietnamese (`--prompts-json`, listed in the prompts
JSON), which the repo has never been run with. Absence of the classes is by construction, as in
the existing benchmark. The 64-label vocabulary is not an absent-class test and none is made on it.

## Reporting

Every set and arm is reported, including those where the new default is worse. For each metric the
delta (default minus classic) and its CI are given; "worse" is stated wherever the point estimate
is adverse, and "distinguishable" only where the CI excludes 0. Disclosed in advance: the
detection / embedding memo of `data/cache/davis_quality` is shared with earlier runs (a cache hit
returns the stored detections of the same code and prompts); the paced runs share the CPU with
whatever else runs on the machine; the retrieval and tracking numbers use OWLv2 PyTorch BF16, the
paced numbers OWLv2 TensorRT FP16, as in sections 2.15 and 2.16. If an item exceeds the time
budget it is reported as not measured with the reason.
