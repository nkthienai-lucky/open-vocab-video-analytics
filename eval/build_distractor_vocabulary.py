"""Build `src/ov_analytics/adapters/distractor_vocabulary.json` from LVIS v1 and WordNet.

The file is the pool of distractor names for vocabulary competition (see
`ov_analytics/adapters/vocab_competition.py`): the 1203 LVIS v1 category names with their synonyms,
and for every category the names of its WordNet hypernyms (so a prompt can be matched against
the hyponyms and hypernyms of a name without WordNet at run time), plus a list of "stuff" words
that LVIS lacks. LVIS annotations are CC BY 4.0; WordNet 3.0 is under the Princeton WordNet licence.

    python eval/build_distractor_vocabulary.py --lvis lvis_v1_val.json --nltk-data <dir> \
        --nltk-path <dir with nltk> --out src/ov_analytics/adapters/distractor_vocabulary.json

Needs `nltk` and its `wordnet` corpus; neither is a dependency of the package.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Hypernyms nearer the root than this depth (entity, physical_entity, object, ...) say nothing.
MIN_ANCESTOR_DEPTH = 3

STUFF = [
    "wall",
    "grass",
    "road",
    "sky",
    "tree",
    "trees",
    "water",
    "floor",
    "ceiling",
    "building",
    "sand",
    "snow",
    "mountain",
    "field",
    "fence",
    "curtain",
    "bush",
    "rock",
    "ground",
    "pavement",
    "sidewalk",
    "dirt",
    "hill",
    "cloud",
    "fog",
    "shadow",
    "window",
    "door",
    "roof",
    "sea",
    "river",
    "lake",
    "waves",
    "forest",
    "hedge",
    "gravel",
    "mud",
    "asphalt",
    "street",
    "path",
    "track",
    "bridge",
    "pole",
    "sign",
    "billboard",
    "stairs",
    "railing",
    "shelf",
    "table",
    "desk",
    "couch",
    "carpet",
    "rug",
    "blanket",
    "sheet",
    "cloth",
    "tent",
    "brick wall",
    "wooden floor",
    "dirt road",
    "tree trunk",
    "snowy ground",
    "grassy field",
    "blue sky",
    "water surface",
    "concrete wall",
    "stone wall",
]


def clean(name: str) -> str:
    name = re.sub(r"_\([^)]*\)", "", name)
    return name.replace("_", " ").strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lvis", type=Path, required=True)
    parser.add_argument("--nltk-data", type=Path, required=True)
    parser.add_argument("--nltk-path", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.nltk_path is not None:
        sys.path.insert(0, str(args.nltk_path))
    import nltk
    from nltk.corpus import wordnet as wn

    nltk.data.path.insert(0, str(args.nltk_data))
    categories = json.loads(args.lvis.read_text())["categories"]
    entries = []
    for cat in sorted(categories, key=lambda c: c["id"]):
        name = clean(cat["name"])
        synonyms = sorted({clean(s) for s in cat["synonyms"]} - {name})
        try:
            synset = wn.synset(cat["synset"])
        except Exception:
            synset = None
        own = {clean(lemma) for lemma in synset.lemma_names()} if synset is not None else set()
        ancestors: set[str] = set()
        if synset is not None:
            for path in synset.hypernym_paths():
                for depth, node in enumerate(path[:-1]):
                    if depth >= MIN_ANCESTOR_DEPTH:
                        ancestors.update(clean(lemma) for lemma in node.lemma_names())
        ancestors -= own | {name, *synonyms}
        entries.append([name, synonyms, sorted(ancestors)])
    out = {
        "source": "LVIS v1.0 categories (CC BY 4.0) and WordNet 3.0 hypernyms",
        "min_ancestor_depth": MIN_ANCESTOR_DEPTH,
        "entries": entries,
        "stuff": STUFF,
    }
    args.out.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(len(entries), "entries", sum(len(e[2]) for e in entries), "ancestor names")


if __name__ == "__main__":
    main()
