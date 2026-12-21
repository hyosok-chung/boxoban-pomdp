"""Partial observability: was the Deadlock decidable from what the agent knew?  (PPO + Map 5M, 5000-5399)

The Map just before each Deadlock push is filled optimistically (unknown -> floor, outer ring -> wall, unknown inner
cells may be targets if fewer than 4 are known, unseen boxes left out), then the state after the push is solved.
opt_after_border False -> lost whatever the unseen cells are; True -> unsolvable only because of what was unseen.

    python experiments/partial_observability/optimistic_fill.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import ppo as agent
from env import TARGET, UNKNOWN, WALL
from paths import MODELS, VALID_LEVELS
from solver import H, W, Puzzle, Solvability, solve

RUN = MODELS / "ppo_map" / "5m"
GLOBAL = {"blocking", "target_fill"}
BORDER = {r * W + c for r in range(H) for c in range(W) if r in (0, H - 1) or c in (0, W - 1)}


def cell(p):
    return p[0] * W + p[1]


def cells(mask):
    return frozenset(int(r) * W + int(c) for r, c in zip(*mask.nonzero()))


def main():
    cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    macro = agent.MacroConfig(**cfg["macro_config"])
    levels = agent.load_boxoban_levels(str(VALID_LEVELS), 6, 5400, require_boxes=4)
    acts = {json.loads(x)["level_idx"]: json.loads(x) for x in open(RUN / "actions.jsonl", encoding="utf-8")}
    rows = []
    for r in csv.DictReader(open(RUN / "eval.csv", encoding="utf-8")):
        if not r["fatal_type"]:
            continue
        k = int(r["level_idx"])
        base = Puzzle.from_rows(levels[k])
        solvable = Solvability(base)
        env = agent.BoxobanEnv(levels, view_size=cfg["view_size"], max_steps=cfg["max_steps"],
                            seed=cfg["seed"] + 20_000, solve_bonus=cfg["solve_bonus"])
        belief = agent.BeliefState.empty()
        belief.update_from_obs(env.reset(level_idx=k))
        found = None
        for a in acts[k]["actions"]:
            before = {cell(b) for b in env.boxes}
            b_before = belief.copy()
            belief = agent.run_macro(env, belief, a, macro).belief
            after = {cell(b) for b in env.boxes}
            if after != before and not env.is_solved() and solvable(env) is False:
                found = (b_before, before, after, cell(env.player))
                break
        assert found is not None and int(env.steps) == int(r["first_dead_step"]), k
        bb, before, after, player = found
        gone, new = before - after, after - before
        known_boxes = {cell(b) for b in bb.boxes}
        assert len(gone) == len(new) == 1 and known_boxes <= before and gone <= known_boxes, k
        unknown = cells(bb.static == UNKNOWN)
        known_t = cells(bb.static == TARGET)
        walls = cells(bb.static == WALL) | (unknown & BORDER)
        targets = known_t if len(known_t) == 4 else known_t | (unknown - BORDER)
        opt = solve(Puzzle(walls, targets, tuple(sorted((known_boxes - gone) | new)), player))
        rows.append(dict(level=k, fatal_type=r["fatal_type"], kind="Global" if r["fatal_type"] in GLOBAL else "Local",
                         step=int(r["first_dead_step"]), opt_after_border=opt))
        print(f"{k:5d} {rows[-1]['kind']:6s} {r['fatal_type']:11s} optimistic after the push: {opt}", flush=True)
    out = HERE / "results" / "optimistic_fill.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(json.dumps(x) + "\n" for x in rows))


if __name__ == "__main__":
    main()
