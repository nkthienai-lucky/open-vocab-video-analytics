"""The distillation phase: vocabulary split, target geometry, selector head, U1 statistic."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training" / "cpu_edge"
SPLIT = json.loads((ROOT / "eval" / "davis_quality" / "split_unseen_names.json").read_text())
RULE = json.loads(
    (ROOT / "eval" / "davis_quality" / "selection_rule_student_distill.json").read_text()
)


def _load(name: str, path: Path) -> ModuleType:
    sys.path.insert(0, str(TRAINING))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(TRAINING))
    return module


vocab = _load("distill_vocab", TRAINING / "distill_vocab.py")


def _categories() -> list[dict[str, Any]]:
    out = []
    for i, (name, synonyms) in enumerate(
        [
            ("person", ["person", "man"]),
            ("bow_(weapon)", ["bow_(weapon)"]),
            ("bow_(decorative_ribbons)", ["bow_(decorative_ribbons)"]),
            ("ladder", ["ladder"]),
            ("lamp", ["lamp"]),
            ("kayak", ["kayak"]),
            ("saddle", ["saddle", "saddle_(on_an_animal)"]),
            ("camel", ["camel"]),
        ],
        start=1,
    ):
        out.append({"id": i, "name": name, "synonyms": synonyms})
    return out


def test_surface_names_are_distinct_and_keep_qualifiers_when_needed() -> None:
    names = vocab.surface_names(_categories())
    assert len(set(names.values())) == len(names)
    assert names[2] == "bow weapon" and names[3] == "bow decorative ribbons"
    assert names[4] == "ladder"


def test_a_name_claims_the_categories_with_that_synonym() -> None:
    claimed = vocab.claimed_categories(["man", "camel", "no such name"], _categories())
    assert claimed == {"man": [1], "camel": [8]}


def test_split_holds_out_only_unclaimed_categories_with_enough_boxes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vocab, "N_HELD_OUT", 2)
    monkeypatch.setattr(vocab, "N_CONTROL", 2)
    categories = _categories()
    counts = {2: 99, 3: 99, 4: 99, 5: 99, 6: 99, 7: 99, 1: 99, 8: 99}
    split = vocab.build_split(categories, counts, seed=3)
    held = {h["id"] for h in split["held_out"]}
    assert held <= {2, 3, 4, 5, 6, 7}  # person and camel are claimed by COCO / DAVIS names
    assert not held & {1, 8}
    training = {vocab.normalise(n) for n in split["train_names"]}
    assert not training & {vocab.normalise(h["name"]) for h in split["held_out"]}
    assert vocab.build_split(categories, counts, seed=3) == split  # deterministic


def test_a_category_below_the_box_floor_is_never_held_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vocab, "N_HELD_OUT", 1)
    monkeypatch.setattr(vocab, "N_CONTROL", 0)
    counts = {4: vocab.MIN_VAL_BOXES - 1, 5: vocab.MIN_VAL_BOXES - 1, 6: vocab.MIN_VAL_BOXES}
    split = vocab.build_split(_categories(), counts, seed=0)
    assert [h["id"] for h in split["held_out"]] == [6]


def test_the_committed_split_is_what_the_rule_says() -> None:
    held = SPLIT["held_out"]
    assert len(held) == 100 and len({h["id"] for h in held}) == 100
    assert SPLIT["n_train_names"] == len(SPLIT["train_names"]) == 1189
    assert len(set(vocab.normalise(n) for n in SPLIT["train_names"])) == 1189
    assert not {vocab.normalise(h["name"]) for h in held} & {
        vocab.normalise(n) for n in SPLIT["train_names"]
    }
    digest = hashlib.sha256("\n".join(SPLIT["train_names"]).encode()).hexdigest()
    assert digest == SPLIT["train_names_sha256"]
    # The 15 DAVIS prompts are training names, and no DAVIS or absent prompt is held out. Nine of
    # the ten absent prompts are training names; "submarine" is not (LVIS only has "submarine
    # sandwich").
    trained = {vocab.normalise(n) for n in SPLIT["train_names"]}
    for name in vocab.DAVIS_PROMPTS:
        assert vocab.normalise(name) in trained, name
    assert [n for n in vocab.ABSENT if vocab.normalise(n) not in trained] == ["submarine"]
    held_names = {vocab.normalise(h["name"]) for h in held}
    assert not held_names & {vocab.normalise(n) for n in vocab.DAVIS_PROMPTS + vocab.ABSENT}
    assert RULE["held_out_names"]["file"].endswith("split_unseen_names.json")


def test_targets_iou_matrix() -> None:
    targets = _load("distill_targets_mod", TRAINING / "distill_targets.py")
    a = np.asarray([[0, 0, 10, 10], [0, 0, 5, 5]], dtype=np.float32)
    b = np.asarray([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    iou = targets.iou_matrix(a, b)
    assert iou[0, 0] == pytest.approx(1.0) and iou[0, 1] == 0.0
    assert iou[1, 0] == pytest.approx(0.25)
    assert targets.iou_matrix(a[:0], b).shape == (0, 2)


def test_no_held_out_category_is_mapped_to_a_training_name() -> None:
    targets = _load("distill_targets_mod2", TRAINING / "distill_targets.py")
    names = ["person", "ladder", "kayak", *vocab.DISTILLED]
    mapping = targets.category_to_name(names, _categories(), {4})
    assert 4 not in mapping  # ladder is held out
    assert mapping[6] == 2  # kayak
    assert 1 not in mapping  # person: COCO's human boxes cover it


def test_selector_head_maximum_is_the_objectness_whatever_the_prompts() -> None:
    torch = pytest.importorskip("torch")
    model_mod = _load("student_model", TRAINING / "model.py")
    holder = model_mod.TextHolder()
    linear = torch.nn.Linear(8, 4)
    head = model_mod.TextHead(torch.randn(4, 8), torch.zeros(4), holder)
    selector = model_mod.ObjectnessSelectorHead(head, 8)
    torch.nn.init.normal_(selector.obj.weight)
    hidden = torch.randn(2, 50, 8)
    del linear
    for prompts in (3, 17):
        holder.text = torch.nn.functional.normalize(torch.randn(prompts, 4), dim=-1)
        logits = selector(hidden)
        assert logits.shape == (2, 50, prompts)
        values = logits.max(-1).values
        assert torch.allclose(values, selector.obj(hidden).squeeze(-1), atol=1e-5)
        index = torch.topk(values, 7, dim=1).indices
        gathered = logits.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, prompts))
        assert gathered.shape == (2, 7, prompts)
        # Row maximum of the gathered anchors is still the objectness: the prompt ranking is
        # the plain text-head ranking and only a constant per anchor was added.
        want = selector.obj(hidden).squeeze(-1).gather(1, index)
        assert torch.allclose(gathered.max(-1).values, want, atol=1e-5)
        plain = selector.proj(hidden) @ holder.text.T
        plain_sel = plain.gather(1, index.unsqueeze(-1).repeat(1, 1, prompts))
        assert torch.equal(gathered.argmax(-1), plain_sel.argmax(-1))


def test_selector_head_picks_the_same_queries_for_different_prompt_sets() -> None:
    torch = pytest.importorskip("torch")
    model_mod = _load("student_model2", TRAINING / "model.py")
    holder = model_mod.TextHolder()
    head = model_mod.TextHead(torch.randn(4, 8), torch.zeros(4), holder)
    selector = model_mod.ObjectnessSelectorHead(head, 8)
    torch.nn.init.normal_(selector.obj.weight)
    hidden = torch.randn(1, 40, 8)
    picked = []
    for prompts in (2, 9):
        holder.text = torch.nn.functional.normalize(torch.randn(prompts, 4), dim=-1)
        picked.append(torch.topk(selector(hidden).max(-1).values, 10, dim=1).indices)
    assert torch.equal(picked[0], picked[1])


def test_paired_margin_u1() -> None:
    from eval.bench_student_unseen_lvis import paired_margin

    ref = {f"c{i}": 0.4 for i in range(30)}
    good = {f"c{i}": 0.3 for i in range(30)}
    bad = {f"c{i}": 0.1 for i in range(30)}
    assert paired_margin(ref, good)["passes_U1"] is True  # 0.3 - 0.2 > 0 in every resample
    assert paired_margin(ref, bad)["passes_U1"] is False
    row = paired_margin(ref, good)
    assert row["ratio_of_means"] == pytest.approx(0.75)
    assert row["categories"] == 30


def _trainer() -> ModuleType:
    pytest.importorskip("transformers")
    pytest.importorskip("cv2")
    return _load("train_distill_mod", TRAINING / "train_distill.py")


def test_augment_keeps_rows_boxes_and_embedding_flags_aligned() -> None:
    trainer = _trainer()
    image = np.zeros((120, 200, 3), dtype=np.uint8)
    boxes = np.asarray(
        [[10, 10, 60, 60], [100, 20, 190, 110], [0, 0, 200, 120], [150, 90, 199, 119]],
        dtype=np.float32,
    )
    for seed in range(40):
        out, new_boxes, kept, valid = trainer.augment(
            image, boxes.copy(), np.random.default_rng(seed)
        )
        h, w = out.shape[:2]
        assert len(new_boxes) == len(kept) == len(valid)
        assert set(kept.tolist()) <= {0, 1, 2, 3}
        assert (new_boxes[:, [0, 2]] >= 0).all() and (new_boxes[:, [0, 2]] <= w).all()
        assert (new_boxes[:, [1, 3]] >= 0).all() and (new_boxes[:, [1, 3]] <= h).all()


def test_a_resumed_epoch_skips_exactly_the_batches_already_done() -> None:
    trainer = _trainer()

    class Epoch:
        epoch = 3

    sampler = trainer.MultiScaleBatches(100, 10, Epoch())
    full = list(sampler)
    sampler.start = 4
    assert len(sampler) == 6
    assert list(sampler) == full[4:]


def test_embedding_loss_is_zero_for_a_perfect_student_and_only_on_the_last_layer() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    trainer = _trainer()
    batch, queries, classes = 2, 6, 5
    holder = SimpleNamespace(record=True, embeds=[])
    trainer._STATE["holder"] = holder
    teacher = torch.nn.functional.normalize(torch.randn(batch, 3, 512), dim=-1)
    indices = [(torch.tensor([0, 2, 4]), torch.tensor([0, 1, 2]))] * batch
    targets = [
        {
            "class_labels": torch.tensor([1, 2, 3]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]] * 3),
            "score_weight": torch.tensor([1.0, 0.5, 1.0]),
            "embeds": teacher[b],
            "has_embed": torch.tensor([1.0, 1.0, 0.0]),
            "negative_weight": torch.ones(classes),
        }
        for b in range(batch)
    ]
    student = torch.randn(batch, queries, 512)
    for b in range(batch):
        student[b, [0, 2, 4]] = teacher[b] * 3.0  # same direction, any norm
    holder.embeds.append(student)
    owner = SimpleNamespace(
        alpha=0.75,
        gamma=2.0,
        num_classes=classes,
        _get_source_permutation_idx=lambda ind: (
            torch.cat([torch.full_like(s, i) for i, (s, _t) in enumerate(ind)]),
            torch.cat([s for s, _t in ind]),
        ),
    )
    outputs = {
        "logits": torch.randn(batch, queries, classes),
        "pred_boxes": torch.full((batch, queries, 4), 0.5),
        "auxiliary_outputs": [],
    }
    last = trainer._distill_loss(owner, outputs, targets, indices, 3.0)
    assert float(last["loss_embed"]) == pytest.approx(0.0, abs=1e-5)
    aux = trainer._distill_loss(
        owner, {k: v for k, v in outputs.items() if k != "auxiliary_outputs"}, targets, indices, 3.0
    )
    assert "loss_embed" not in aux and "loss_vfl" in aux
    holder.embeds[-1] = torch.randn(batch, queries, 512)
    worse = trainer._distill_loss(owner, outputs, targets, indices, 3.0)
    assert float(worse["loss_embed"]) > 0.5
