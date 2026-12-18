"""Fixed prompt sets for the new-default gap measurements (STATUS 2.17).

Writes `eval/davis_quality/new_default_gap_prompts.json`. Nothing here runs a model. The 49 extra
names of the 64-label vocabulary are `random.Random(0).sample` of the LVIS entries of the
distractor pool that are not synonyms, hyponyms or hypernyms of any of the 15 DAVIS prompts and
share no word with them (`excluded_by_name`), so that adding them does not just add more names for
the same objects.

    PYTHONPATH=src:. python -m eval.build_gap_prompts
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ov_analytics.adapters import vocab_competition as vc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "davis_quality" / "new_default_gap_prompts.json"
BASE = json.loads((ROOT / "eval" / "davis_quality" / "retrieval_queries.json").read_text())[
    "index_vocabulary"
]


def _prompt(name: str) -> str:
    return f"{'an' if name[0] in 'aeiou' else 'a'} {name}"


def main() -> None:
    pool = vc.load_pool("full")
    n_entries = len(vc._raw_pool()["entries"])
    excluded = vc.excluded_by_name(pool, BASE)
    candidates = [pool.names[i] for i in range(n_entries) if not excluded[i]]
    extra = random.Random(0).sample(candidates, 49)
    sets = {
        # Hypernyms of what DAVIS annotates (person, animals, vehicles).
        "hypernym3": ["a person", "an animal", "a vehicle"],
        # Attribute phrases, and the same nouns without the attribute as the control.
        "attr8": [
            "a red car",
            "a white van",
            "a black dog",
            "a brown horse",
            "a person wearing a red shirt",
            "a blue bicycle",
            "a black and white cow",
            "a yellow motorcycle",
        ],
        "attr_plain8": [
            "a car",
            "a van",
            "a dog",
            "a horse",
            "a person",
            "a bicycle",
            "a cow",
            "a motorcycle",
        ],
        # The 15 DAVIS prompts plus 49 other LVIS names.
        "lvis64": [*BASE, *[_prompt(n) for n in extra]],
        # Vietnamese (no diacritics are stripped) and the English control of the same three.
        "vi3": ["xe máy", "con chó", "người"],
        "en3": ["a motorcycle", "a dog", "a person"],
    }
    absent_vi = [
        "con voi",
        "hươu cao cổ",
        "ngựa vằn",
        "chim cánh cụt",
        "đàn piano",
        "đàn violin",
        "tủ lạnh",
        "lò vi sóng",
        "bánh pizza",
        "tàu ngầm",
    ]
    report = {
        "description": "Prompt sets for STATUS 2.17; see eval/davis_quality/"
        "protocol_new_default_gaps.md. Built by eval/build_gap_prompts.py.",
        "sets": sets,
        "absent_vietnamese": absent_vi,
        "extra_lvis_names": [_prompt(n) for n in extra],
        "candidate_pool_size": len(candidates),
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
