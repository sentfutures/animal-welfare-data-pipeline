#!/usr/bin/env python3
"""compares description-level Vendi between two SDF runs (subtypes experiment).

The subtype intervention acts on the layer-2 description first; this measures
content diversity there, before drafting and revision attenuate it.

    python experiments/subtypes/description_vendi.py \\
        --runs outputs/sdf/runs/<control> outputs/sdf/runs/<subtypes> \\
        --embed-model gemini-embedding-001
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared import embeddings, utils
from evals.diversity import vendi_score


def descriptions_of(run_dir: Path) -> list[str]:
    """the layer-2 descriptions of a run, from its plans stage file."""
    candidates = sorted(run_dir.glob("*/plans.jsonl"))
    assert candidates, f"no plans.jsonl under {run_dir}"
    records = utils.load_jsonl(candidates[0])
    return [r["description"] for r in records if r.get("description")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs=2, type=Path, required=True,
                        help="control run dir, then intervention run dir")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--embed-model", default="gemini-embedding-001")
    args = parser.parse_args()

    embeddings.init(args.config)
    results = {}
    for run_dir in args.runs:
        texts = descriptions_of(run_dir)
        X = embeddings.embed_texts(texts, model=args.embed_model)
        v = vendi_score(X)
        results[run_dir.name] = (v, len(texts))
        print(f"{run_dir.name}: vendi {v:.2f} of {len(texts)} (ratio {v/len(texts):.3f})")

    (control, (cv, cn)), (arm, (av, an)) = results.items()
    delta = (av / an) / (cv / cn) - 1.0
    print(f"\ndescription vendi ratio change vs {control}: {delta:+.1%}")


if __name__ == "__main__":
    main()
