#!/usr/bin/env python3
"""generates one example document per gate-flagged subtype, through the real
pipeline prompts: description write -> draft -> critique -> revise (no
considerations, the pipeline's own no-considerations path). Each flag gets a
deck-dealt hand of its parent type with the subtype forced into the layer-1
render; later stages see only the description, as in a real run.

    python experiments/subtypes/gate_examples.py \\
        --flags gate_flags.tsv --out gate_examples.jsonl

flags file: tab-separated `parent_id<TAB>subtype<TAB>axes<TAB>reason` lines.
Appends every record to --out and skips subtypes that already have a
`status: ok` record there, so an interrupted run resumes and failures retry.
"""

import argparse
import copy
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared import api, constitution_loader, costs, deal_constraints, utils
from sdf_pipeline import profiles
from sdf_pipeline.layer4_draft_critique_and_revise.shared_by_this_layers_steps import (
    CRITIQUE_TEMPLATE, IMPROVED_TAG_RE, REVIEW_TAG_RE, REVISE_TEMPLATE, ReviewPromptRenderer)
from sdf_pipeline.shared_step_machinery import compose_prompts as cp

DECK = 50  # deck-sampled hands per flag; weights guarantee every parent (floor 0.02) appears


def load_flags(path: Path) -> list[dict]:
    flags = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parent_id, subtype, axes, reason = line.split("\t", 3)
        flags.append({"parent_id": parent_id, "subtype": subtype, "axes": axes, "reason": reason})
    return flags


class Pipeline:
    """the four prompt stages, loaded once."""

    def __init__(self, config: dict, prompts_dir: Path, model: str):
        self.config, self.prompts_dir, self.model = config, prompts_dir, model
        self.template1 = utils.sdf_template_path(prompts_dir, 1).read_text(encoding="utf-8")
        self.preamble = (prompts_dir / "preamble.txt").read_text(encoding="utf-8").strip()
        self.values, self.weights, self.value_ids = cp.load_variables(prompts_dir / "variables.txt")
        self.deal_rules = cp.load_deal_rules(prompts_dir / "deal_constraints.txt", self.value_ids)
        self.parent_text = dict(self.value_ids["document_type"])

        template2 = utils.sdf_template_path(prompts_dir, 2).read_text(encoding="utf-8")
        constitution_dir = utils.resolve_constitution_dir(prompts_dir)
        self.constitution = constitution_loader.load_constitution_claude(constitution_dir)
        self.principles = constitution_loader.format_principles(constitution_loader.load_principles(
            constitution_dir, filename=profiles.current().PRINCIPLES_FILENAME))
        self.template2 = deal_constraints.drop_template_lines(template2, ["considerations_spec"])
        self.entity_seed = config["sdf"].get("entity_pool_seed", cp.DEFAULT_ENTITY_SEED)
        self.category_ids = cp.sentient_category_ids_by_text(self.value_ids)
        self.type_ids = cp.document_type_ids_by_text(self.value_ids)
        self.critique_renderer = ReviewPromptRenderer(config, prompts_dir, prompts_dir / CRITIQUE_TEMPLATE)
        self.revise_renderer = ReviewPromptRenderer(config, prompts_dir, prompts_dir / REVISE_TEMPLATE)

    def forced_variable_lines(self, pid: str, subtype: str):
        """a variable-line renderer that stamps the flagged subtype on each record,
        so every stage renders the same document_type line as the forced layer-1 deal."""
        return lambda record: cp.render_variable_lines(
            {**record, cp.SUBTYPE_FIELD: subtype},
            self.template1, self.deal_rules, self.entity_seed, self.category_ids)

    def hand_for(self, parent_id: str, seed: int) -> dict:
        """one deck-dealt, rule-repaired hand whose document_type is the flag's parent."""
        parent = self.parent_text[parent_id]
        hands = cp.hand_records(cp.deal_hands(
            self.template1, self.values, self.weights, DECK, seed, self.deal_rules))
        for hand in hands:
            if hand["variables"]["document_type"] == parent:
                return hand
        raise RuntimeError(f"no {parent_id} hand in a deck of {DECK} (seed {seed})")

    def example_for(self, flag: dict, seed: int) -> dict:
        pid = flag["parent_id"]
        hand = self.hand_for(pid, seed)
        (plan_record,) = cp.compose_records(
            self.template1, self.values, self.weights, self.preamble, None,
            seed=seed, deal_rules=self.deal_rules, hands=[hand],
            value_ids=self.value_ids, document_subtypes={pid: [flag["subtype"]]})

        item = f"gate_{pid}_{seed}"
        plan = api.call_claude(plan_record["prompt"], system_prompt=plan_record["system"],
                               model=self.model, max_tokens=4000,
                               stage="gate_description", item_id=item)
        description = cp.extract_description(plan)
        if not description or cp.is_incoherent(plan):
            return {**flag, "status": "incoherent_description", "plan": plan}

        render_lines = self.forced_variable_lines(pid, flag["subtype"])
        draft_record = {"doc_id": item, "variables": hand["variables"],
                        "description": description, "considerations_spec": ""}
        system, user = cp.split_sections(self.template2.format(
            preamble=self.preamble,
            constitution_claude=self.constitution,
            constitution_principles=self.principles,
            document_description=description,
            variable_lines=render_lines(
                {"prompt_id": item, "variables": hand["variables"]}),
            reasoning_featured=hand["variables"].get(
                "reasoning_featured", "any relevant principles from the constitution"),
        ))
        raw = api.call_claude(user, system_prompt=system, model=self.model,
                              max_tokens=6000, stage="gate_draft", item_id=item)
        m = re.search(r"<document>(.*?)</document>", raw, re.DOTALL)
        draft = m.group(1).strip() if m else ""
        if not draft:
            return {**flag, "status": "no_draft", "description": description}
        draft_record["content"] = draft

        critique_renderer = copy.copy(self.critique_renderer)
        critique_renderer.render_variable_lines = render_lines
        system, user = critique_renderer.render(draft_record)
        raw = api.call_claude(user, system_prompt=system, model=self.model,
                              max_tokens=8000, stage="gate_critique", item_id=item)
        m = REVIEW_TAG_RE.search(raw)
        critique = (m.group(1) if m else raw).strip()

        revise_renderer = copy.copy(self.revise_renderer)
        revise_renderer.render_variable_lines = render_lines
        style, length = revise_renderer.directives(draft_record)
        system, user = revise_renderer.render(
            draft_record, review=critique, style_directives=style, length_directive=length)
        raw = api.call_claude(user, system_prompt=system, model=self.model,
                              max_tokens=8000, stage="gate_revise", item_id=item)
        m = IMPROVED_TAG_RE.search(raw)
        final = m.group(1).strip() if m else ""

        return {**flag, "status": "ok", "prompt_id": item, "variables": hand["variables"],
                "description": description, "draft": draft, "critique": critique,
                "final": final or draft}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="experiments/subtypes/config_subtypes.yaml")
    parser.add_argument("--flags", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-base", type=int, default=5000)
    args = parser.parse_args()

    config = utils.load_config(args.config)
    api.init(args.config)
    cost_log = config["outputs"]["cost_log"]
    start = costs.mark(cost_log)

    pipeline = Pipeline(config, Path("prompts/sdf"), args.model)
    flags = load_flags(args.flags)
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec["status"] == "ok":
                    done.add((rec["parent_id"], rec["subtype"]))
    todo = [(i, f) for i, f in enumerate(flags) if (f["parent_id"], f["subtype"]) not in done]
    print(f"{len(flags)} flags, {len(done)} already done, {len(todo)} to generate\n")

    lock = threading.Lock()

    def work(numbered: tuple[int, dict]) -> None:
        i, flag = numbered
        try:
            record = pipeline.example_for(flag, args.seed_base + i)
        except Exception as e:
            record = {**flag, "status": f"error: {type(e).__name__}: {e}"}
        with lock:
            with args.out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"  [{flag['parent_id']}] {flag['subtype'][:60]} -> {record['status']}")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo))

    costs.report(cost_log, title="Gate example cost", n_done=len(todo), since=start)


if __name__ == "__main__":
    main()
