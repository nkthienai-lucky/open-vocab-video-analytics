"""Diagnostic: does the text-conditioned student fail on unseen names at the proposals or the text?

For the LVIS images of `bench_cpu_edge_open_vocab` (same seeded sample), measures

1. class-agnostic recall of GT boxes of the unseen (or trained, as control) names: the fraction of
   GT boxes that ANY of the top-100 queries (ranked by max prompt score) hits at IoU >= 0.5, at
   several score floors, for the student (PyTorch, 512 input) and OWL-ViT base/32 (768);
2. for each GT box the matched query (highest IoU among the top-100), the rank of the true name
   among ~1200 LVIS names scored by the matched query's pre-matmul class-head features (student)
   or its class embedding (OWL-ViT).

Not a repository benchmark; one run, CPU only. Run with the GPU venv from the main checkout:

    PYTHONPATH=<exp worktree> data/venv-gpu/bin/python eval/diag_student_proposals_vs_embedding.py \
        --repo <main repo> --out <result.json>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

TEMPLATE = "a photo of a {}"
FLOORS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3)
TOP_K = 100
INDIRECT = ("duck", "owl", "pigeon", "parrot", "polar bear")


def normalise(text: str) -> str:
    text = re.sub(r"_?\(.*?\)", "", text).replace("_", " ").replace("-", " ")
    return " ".join(text.lower().split())


def category_ids(names: list[str], categories: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in names:
        hits = [
            int(c["id"])
            for c in categories
            if normalise(name) in {normalise(s) for s in c["synonyms"]}
        ]
        if len(hits) == 1:
            out[name] = hits[0]
    return out


def iou_matrix(boxes: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """`boxes [Q,4]`, `gt [G,4]` xyxy -> `[Q,G]`."""
    x1 = np.maximum(boxes[:, None, 0], gt[None, :, 0])
    y1 = np.maximum(boxes[:, None, 1], gt[None, :, 1])
    x2 = np.minimum(boxes[:, None, 2], gt[None, :, 2])
    y2 = np.minimum(boxes[:, None, 3], gt[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    area_b = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def cxcywh_to_xyxy(b: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.stack(
        [
            (b[:, 0] - b[:, 2] / 2) * w,
            (b[:, 1] - b[:, 3] / 2) * h,
            (b[:, 0] + b[:, 2] / 2) * w,
            (b[:, 1] + b[:, 3] / 2) * h,
        ],
        axis=1,
    )


class Probe:
    """One detector: `run(bgr, prompt_index_set) -> (scores [Q,P], boxes_xyxy [Q,4], feats [Q,D])`."""

    name: str

    def run(self, bgr: np.ndarray, prompts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def name_scores(self, feats: np.ndarray, text: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class StudentProbe(Probe):
    name = "student512"

    def __init__(self, repo: Path, texts: Any) -> None:
        from model import build_student  # training/cpu_edge/model.py
        from vocabulary import TRAIN_NAMES

        self.texts = texts
        self.cache: dict[tuple[str, ...], torch.Tensor] = {}
        data = repo / "data" / "cpu-edge"
        ck = torch.load(
            data / "runs" / "dfine_n_text" / "final.pt", map_location="cpu", weights_only=True
        )
        assert list(ck["names"]) == TRAIN_NAMES
        model, holder = build_student(
            data, num_labels=len(TRAIN_NAMES), base=str(ck["args"].get("base", "nano"))
        )
        model.load_state_dict(ck["model"])
        self.model = model.eval()
        self.holder = holder
        self.feat: list[torch.Tensor] = []
        head = self.model.model.decoder.class_embed[-1]
        head.proj.register_forward_hook(lambda _m, _i, out: self.feat.append(out.detach()))
        self.size = 512

    def run(self, bgr: np.ndarray, prompts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = bgr.shape[:2]
        resized = cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        px = torch.from_numpy(cv2.dnn.blobFromImage(resized, 1.0 / 255.0, swapRB=True))
        key = tuple(prompts)
        if key not in self.cache:
            self.cache[key] = self.texts(prompts)
        self.holder.text = self.cache[key]
        self.feat.clear()
        with torch.inference_mode():
            out = self.model(pixel_values=px)
        scores = out.logits[0].sigmoid().numpy()
        feats = self.feat[-1][0].numpy()
        # sanity: the final logits are feats @ text.T plus one LQE offset per query (D-FINE's
        # location-quality term, identical across classes), so class ranking is unaffected.
        diff = out.logits[0].numpy() - feats @ self.holder.text.numpy().T
        assert float(diff.std(axis=1).max()) < 1e-3, "hooked features mismatch"
        return scores, cxcywh_to_xyxy(out.pred_boxes[0].numpy(), w, h), feats

    def name_scores(self, feats: np.ndarray, text: np.ndarray) -> np.ndarray:
        return feats @ text.T


class OwlProbe(Probe):
    name = "owlvit768"

    def __init__(self) -> None:
        from transformers import OwlViTForObjectDetection, OwlViTProcessor

        self.proc = OwlViTProcessor.from_pretrained(
            "google/owlvit-base-patch32", local_files_only=True
        )
        self.model = OwlViTForObjectDetection.from_pretrained(
            "google/owlvit-base-patch32", local_files_only=True
        ).eval()

    def text(self, names: list[str]) -> np.ndarray:
        tok = self.proc.tokenizer(
            [TEMPLATE.format(n) for n in names],
            padding="max_length",
            max_length=16,
            truncation=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            t = self.model.owlvit.get_text_features(**tok)
        t = t.pooler_output if hasattr(t, "pooler_output") else t
        return torch.nn.functional.normalize(t.float(), dim=-1).numpy()

    def run(self, bgr: np.ndarray, prompts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.proc(
            text=[[TEMPLATE.format(p) for p in prompts]], images=rgb, return_tensors="pt"
        )
        with torch.inference_mode():
            out = self.model(**inputs)
        scores = out.logits[0].sigmoid().numpy()
        feats = torch.nn.functional.normalize(out.class_embeds[0].float(), dim=-1).numpy()
        return scores, cxcywh_to_xyxy(out.pred_boxes[0].numpy(), w, h), feats

    def name_scores(self, feats: np.ndarray, text: np.ndarray) -> np.ndarray:
        return feats @ text.T


def analyse(
    probe: Probe,
    images: list[dict[str, Any]],
    gt: dict[int, dict[int, list[tuple[float, ...]]]],
    target_ids: dict[str, int],
    bench_prompts: list[str],
    all_names: list[str],
    all_name_cat: list[int],
    text_all: np.ndarray,
    image_dir: Path,
) -> dict[str, Any]:
    id_to_name = {v: k for k, v in target_ids.items()}
    recall = {f"{f}": [] for f in FLOORS}
    recall_all: list[bool] = []
    gt_rows: list[dict[str, Any]] = []
    rank_primary: list[int] = []
    rank_best: list[int] = []
    rows: list[dict[str, Any]] = []
    cat_pos = {c: i for i, c in enumerate(all_name_cat)}
    for n, image in enumerate(images):
        image_id = int(image["id"])
        bgr = cv2.imread(str(image_dir / f"{image_id:012d}.jpg"))
        targets = [
            (cid, b)
            for cid, boxes in gt.get(image_id, {}).items()
            if cid in id_to_name
            for b in boxes
        ]
        if not targets:
            continue
        scores, boxes, feats = probe.run(bgr, bench_prompts)
        order = np.argsort(-scores.max(1))[:TOP_K]
        gt_boxes = np.asarray([b for _c, b in targets], dtype=np.float64)
        iou = iou_matrix(boxes.astype(np.float64), gt_boxes)  # [Q,G]
        top_score = scores.max(1)[order]
        sims = probe.name_scores(feats, text_all)  # [Q,N]
        for g, (cid, _b) in enumerate(targets):
            col = iou[:, g]
            for f in FLOORS:
                keep = order[top_score >= f]
                recall[f"{f}"].append(bool(len(keep) and (col[keep] >= 0.5).any()))
            recall_all.append(bool((col >= 0.5).any()))
            gb = gt_boxes[g]
            gt_rows.append(
                {
                    "name": id_to_name[cid],
                    "area": float((gb[2] - gb[0]) * (gb[3] - gb[1])),
                    "img_area": float(bgr.shape[0] * bgr.shape[1]),
                    "top100_any": bool((col[order] >= 0.5).any()),
                    "top100_score": float(top_score[col[order] >= 0.5].max())
                    if (col[order] >= 0.5).any()
                    else 0.0,
                    "any": bool((col >= 0.5).any()),
                    "best_iou_top100": float(col[order].max()),
                }
            )
            cand = order[col[order] >= 0.5]
            if not len(cand):
                continue
            true_pos = cat_pos[cid]
            ranks = []
            for q in cand:
                s = sims[q]
                ranks.append(int((s > s[true_pos]).sum()) + 1)
            primary = int(cand[np.argmax(col[cand])])
            s = sims[primary]
            r1 = int((s > s[true_pos]).sum()) + 1
            rank_primary.append(r1)
            rank_best.append(min(ranks))
            # rank among only the target names of the set
            tpos = [cat_pos[c] for c in target_ids.values()]
            rows.append(
                {
                    "name": id_to_name[cid],
                    "rank_all": r1,
                    "rank_best_matched": min(ranks),
                    "rank_in_set": int((s[tpos] > s[true_pos]).sum()) + 1,
                    "n_matched_candidates": len(cand),
                    "max_prompt_score": float(scores[primary].max()),
                    "score_true_prompt": (
                        float(scores[primary][bench_prompts.index(id_to_name[cid])])
                        if id_to_name[cid] in bench_prompts
                        else None
                    ),
                }
            )
        if n % 50 == 0:
            print(f"  {probe.name} {n}/{len(images)}", flush=True)

    def acc(rk: list[int]) -> dict[str, float]:
        a = np.asarray(rk)
        return {
            "n": int(len(a)),
            "top1": float((a <= 1).mean()),
            "top5": float((a <= 5).mean()),
            "top10": float((a <= 10).mean()),
            "median_rank": float(np.median(a)),
        }

    n_gt = len(recall_all)
    per_name: dict[str, Any] = {}
    for name in target_ids:
        sel = [r for r in rows if r["name"] == name]
        if sel:
            per_name[name] = {
                "matched": len(sel),
                "top1": float(np.mean([r["rank_all"] <= 1 for r in sel])),
                "top5": float(np.mean([r["rank_all"] <= 5 for r in sel])),
                "top1_in_set": float(np.mean([r["rank_in_set"] <= 1 for r in sel])),
            }
    in_set = [r["rank_in_set"] for r in rows]
    return {
        "gt_boxes": n_gt,
        "recall_top100_by_floor": {k: float(np.mean(v)) for k, v in recall.items()},
        "recall_all_queries": float(np.mean(recall_all)),
        "matched_boxes_top100": len(rank_primary),
        "rank_among_all_names": acc(rank_primary),
        "rank_among_all_names_best_of_matched": acc(rank_best),
        "rank_among_set_names": acc(in_set),
        "per_name": per_name,
        "rows": rows,
        "gt_rows": gt_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=[], help="run only these labels")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    repo = args.repo
    sys.path.insert(0, str(repo / "training" / "cpu_edge"))
    from model import TEXT_MODEL  # noqa: F401
    from transformers import AutoTokenizer, OwlViTModel

    vocab: dict[str, Any] = {}
    exec((repo / "training" / "cpu_edge" / "vocabulary.py").read_text(), vocab)
    lvis = json.loads((repo / "data" / "raw" / "lvis" / "lvis_v1_val.json").read_text())
    val2017 = {int(im["id"]): im for im in lvis["images"] if "/val2017/" in im["coco_url"]}
    gt: dict[int, dict[int, list[tuple[float, ...]]]] = {}
    for ann in lvis["annotations"]:
        iid = int(ann["image_id"])
        if iid in val2017:
            x, y, w, h = ann["bbox"]
            gt.setdefault(iid, {}).setdefault(int(ann["category_id"]), []).append(
                (x, y, x + w, y + h)
            )

    unseen = category_ids([n for n in vocab["UNSEEN"] if n not in INDIRECT], lvis["categories"])
    distilled = category_ids(vocab["DISTILLED"], lvis["categories"])
    counts = {n: sum(len(c.get(cid, [])) for c in gt.values()) for n, cid in distilled.items()}
    seen_names = sorted(counts, key=lambda n: (-counts[n], n))[:24]
    sets = {
        "unseen": (sorted(unseen), unseen),
        "trained": (seen_names, {n: distilled[n] for n in seen_names}),
    }
    images: dict[str, list[dict[str, Any]]] = {}
    for key, (_n, ids) in sets.items():
        wanted = set(ids.values())
        with_gt = sorted(i for i, cats in gt.items() if wanted & cats.keys())
        rng = np.random.default_rng(0)
        chosen = sorted(rng.permutation(with_gt)[:400].tolist())
        images[key] = [val2017[int(i)] for i in chosen]
        if args.limit:
            images[key] = images[key][: args.limit]
    # Scored targets: names with >= 10 boxes, as in the benchmark.
    scored: dict[str, dict[str, int]] = {}
    for key, (names, ids) in sets.items():
        imgset = {int(i["id"]) for i in images[key]}
        scored[key] = {
            n: ids[n]
            for n in names
            if sum(len(gt.get(i, {}).get(ids[n], [])) for i in imgset)
            >= (10 if not args.limit else 1)
        }
    print({k: list(v) for k, v in scored.items()})

    # ~1200 LVIS names; target names use the bench surface form.
    bench_surface = {cid: n for _k, (_nm, ids) in sets.items() for n, cid in ids.items()}
    all_cat = [int(c["id"]) for c in lvis["categories"]]
    all_names = [bench_surface.get(int(c["id"]), normalise(c["name"])) for c in lvis["categories"]]
    print("names", len(all_names), "unique", len(set(all_names)))

    tok = AutoTokenizer.from_pretrained(TEXT_MODEL, local_files_only=True)
    clip = OwlViTModel.from_pretrained(TEXT_MODEL, local_files_only=True).eval()

    def texts(names: list[str]) -> torch.Tensor:
        enc = tok(
            [TEMPLATE.format(n) for n in names],
            padding="max_length",
            max_length=16,
            truncation=True,
            return_tensors="pt",
        )
        chunks = []
        with torch.inference_mode():
            for i in range(0, len(names), 256):
                sl = {k: v[i : i + 256] for k, v in enc.items()}
                chunks.append(clip.text_projection(clip.text_model(**sl).pooler_output))
        return torch.nn.functional.normalize(torch.cat(chunks).float(), dim=-1).clone()

    text_all = texts(all_names).numpy()
    image_dir = repo / "data" / "cpu-edge" / "val2017"

    student = StudentProbe(repo, texts)
    owl = OwlProbe()
    result: dict[str, Any] = {
        "names_total": len(all_names),
        "scored": {k: list(v) for k, v in scored.items()},
    }
    for key, (names, _ids) in sets.items():
        # Prompt set of the benchmark: all names of the set (19 for unseen, 24 for trained).
        bench_prompts = list(names)
        # The student picks its queries with the prompt set (D-FINE two-stage selection), so it is
        # also run with the full ~1200-name vocabulary as prompts.
        for label, probe, prompts in (
            ("student512", student, bench_prompts),
            ("student512_wide_prompts", student, all_names),
            ("student512_train_prompts", student, list(vocab["TRAIN_NAMES"])),
            ("owlvit768", owl, bench_prompts),
        ):
            if args.only and label not in args.only:
                continue
            print(f"== {key} / {label}", flush=True)
            result.setdefault(key, {})[label] = analyse(
                probe,
                images[key],
                gt,
                scored[key],
                prompts,
                all_names,
                all_cat,
                text_all,
                image_dir,
            )
            r = result[key][label]
            print(
                json.dumps(
                    {k: v for k, v in r.items() if k not in ("rows", "per_name", "gt_rows")}
                ),
                flush=True,
            )
            args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
