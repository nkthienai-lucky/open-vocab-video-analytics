"""The margin arithmetic of the OWLv2 adapter, on real tensors (needs the gpu extra)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ov_analytics.adapters.owlv2 import Owlv2Adapter

torch = pytest.importorskip("torch", reason="needs the gpu extra")


def _class_predictor(feats: Any, embeds: Any, mask: Any) -> tuple[Any, None]:
    logits = torch.einsum("bnd,bqd->bnq", feats, embeds)
    return torch.where(mask.unsqueeze(1) == 0, torch.finfo(logits.dtype).min, logits), None


def test_margin_is_the_prompt_logit_minus_the_best_unmasked_distractor() -> None:
    adapter: Any = Owlv2Adapter(device="cpu")
    adapter._model = SimpleNamespace(objectness_predictor=None)
    feats = torch.eye(3).unsqueeze(0)  # three patches, three dims
    prompts = torch.tensor([[[1.0, 0.0, 0.0]]])  # one prompt that matches patch 0
    distractors = torch.tensor([[[0.5, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]])
    # The third distractor is masked out: it would otherwise beat the prompt on patch 2.
    mask = torch.tensor([[True, True, False]])
    competitor, _ = _class_predictor(feats, distractors, mask)
    competitor_max = competitor.float().max(dim=-1).values
    logits, _ = _class_predictor(feats, prompts, torch.tensor([[True]]))
    results = [{"scores": torch.tensor([0.9, 0.9, 0.9])}]
    out = adapter._with_objectness(
        results,
        image_feats=feats,
        logits=logits,
        score_threshold=-1.0,
        torch_mod=torch,
        with_objectness=False,
        competitor_max=competitor_max,
    )
    # patch 0: 1.0 - 0.5; patch 1: 0.0 - 2.0; patch 2: 0.0 - 0.0, the masked 3.0 does not count
    np.testing.assert_allclose(out[0]["margin"].numpy(), [0.5, -2.0, 0.0], atol=1e-6)


def test_masked_distractors_never_win_even_when_all_are_masked() -> None:
    competitor, _ = _class_predictor(
        torch.ones(1, 2, 3), torch.ones(1, 4, 3), torch.zeros(1, 4, dtype=torch.bool)
    )
    assert float(competitor.max()) < -1e30


def test_a_pipeline_with_every_distractor_masked_keeps_the_box_with_a_bounded_margin() -> None:
    adapter: Any = Owlv2Adapter(device="cpu")
    adapter._model = SimpleNamespace(objectness_predictor=None)
    feats = torch.ones(1, 2, 3)
    logits = torch.ones(1, 2, 1)
    competitor, _ = _class_predictor(
        feats, torch.ones(1, 4, 3), torch.zeros(1, 4, dtype=torch.bool)
    )
    out = adapter._with_objectness(
        [{"scores": torch.tensor([0.9, 0.9])}],
        image_feats=feats,
        logits=logits,
        score_threshold=-1.0,
        torch_mod=torch,
        with_objectness=False,
        competitor_max=competitor.float().max(dim=-1).values,
    )
    np.testing.assert_allclose(out[0]["margin"].numpy(), [1000.0, 1000.0])


def test_the_revision_of_a_local_checkpoint_is_its_text_weights() -> None:
    def tower(seed: int) -> Any:
        torch.manual_seed(seed)
        layer = torch.nn.Linear(4, 4)
        return SimpleNamespace(
            owlv2=SimpleNamespace(
                text_projection=torch.nn.Linear(4, 4),
                text_model=SimpleNamespace(
                    final_layer_norm=torch.nn.LayerNorm(4),
                    embeddings=SimpleNamespace(position_embedding=torch.nn.Embedding(3, 4)),
                    encoder=SimpleNamespace(layers=[layer]),
                ),
            ),
            config=SimpleNamespace(_commit_hash=None),
        )

    adapter: Any = Owlv2Adapter(device="cpu")
    adapter._model = tower(0)
    first = adapter._text_encoder_revision()
    assert first is not None and first == adapter._text_encoder_revision()
    adapter._model = tower(1)
    assert adapter._text_encoder_revision() != first


def test_a_hub_commit_hash_is_used_as_it_is() -> None:
    adapter: Any = Owlv2Adapter(device="cpu")
    adapter._model = SimpleNamespace(config=SimpleNamespace(_commit_hash="abc123"))
    assert adapter._text_encoder_revision() == "abc123"
    adapter._model = SimpleNamespace(config=SimpleNamespace(_commit_hash=None))
    assert adapter._text_encoder_revision() is None
