"""Evaluate a trained model and type its failures with the solver.

Actions are sampled from the masked policy (seed sample_seed * 100000 + level_idx).  After every push the solver
checks whether the level is still solvable (grading only).  fatal_type of the push that made it unsolvable:
  dead_square    the pushed box can never reach any target                  (Local)
  freeze         some box off target is frozen against walls / boxes        (Local)
  target_fill    the pushed box went onto a target and that blocks the rest (Global)
  blocking       none of the above: an obstruction of paths / order         (Global)

    python src/evaluate.py --model ppo_map/5m --out eval.csv [--actions-out actions.jsonl]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import ppo as agent
from paths import VALID_LEVELS, model_dir
from solver import Puzzle, Solvability, dead_squares, neighbor

FIELDS = ["level_idx", "solved", "steps", "decisions", "on_target_max", "first_dead_step", "fatal_type"]


def frozen_boxes(walls, dead, boxes) -> set:
    """Boxes that can never move again (standard freeze test: while a neighboring box is
    checked, the box under test counts as a wall)."""
    boxes = set(boxes)

    def axis_blocked(box, axis, walls_now) -> bool:
        a, b = neighbor(box, 2 * axis), neighbor(box, 2 * axis + 1)  # U/D, then L/R
        if a is None or b is None or a in walls_now or b in walls_now:
            return True
        if a in dead and b in dead:
            return True
        return any(n in boxes and n not in walls_now and is_frozen(n, walls_now | {box})
                   for n in (a, b))

    def is_frozen(box, walls_now) -> bool:
        return axis_blocked(box, 0, walls_now) and axis_blocked(box, 1, walls_now)

    return {box for box in boxes if is_frozen(box, set(walls))}


def fatal_type(base: Puzzle, dead, before: set, after: set) -> str:
    moved = after - before
    if any(c in dead for c in moved):
        return "dead_square"
    if any(b not in base.targets for b in frozen_boxes(base.walls, dead, after)):
        return "freeze"
    if moved and all(c in base.targets for c in moved):
        return "target_fill"
    return "blocking"


class FatalTracker:
    """First unsolvable state of an episode and the type of the push that caused it."""

    def __init__(self, rows, env):
        self.base = Puzzle.from_rows(rows)
        self.dead = dead_squares(self.base.walls, self.base.targets)
        self.solvable = Solvability(self.base)
        self.boxes = {r * 10 + c for r, c in env.boxes}
        self.on_target_max = env.boxes_on_target_count()
        self.first_dead_step, self.fatal_type = "", ""

    def update(self, env) -> None:
        """Call after every decision executed in the real environment."""
        boxes = {r * 10 + c for r, c in env.boxes}
        if self.first_dead_step == "" and boxes != self.boxes and self.solvable(env) is False:
            self.first_dead_step = int(env.steps)
            self.fatal_type = fatal_type(self.base, self.dead, self.boxes, boxes)
        self.boxes = boxes
        self.on_target_max = max(self.on_target_max, env.boxes_on_target_count())


@torch.no_grad()
def play(policy, cfg, levels, k: int, device, sample_seed: int) -> tuple[dict, list[int]]:
    env = agent.BoxobanEnv(levels, view_size=cfg["view_size"], max_steps=cfg["max_steps"],
                        seed=cfg["seed"] + 20_000, solve_bonus=cfg["solve_bonus"])
    macro = agent.MacroConfig(**cfg["macro_config"])
    belief = agent.BeliefState.empty()
    belief.update_from_obs(env.reset(level_idx=k))
    tracker = FatalTracker(levels[k], env)
    gen = torch.Generator(device=device).manual_seed(sample_seed * 100_000 + k)
    actions = []
    for _ in range(macro.max_macros):
        view = agent.policy_view(SimpleNamespace(belief=belief, env=env), macro.observation)
        mask = agent.valid_macro_mask(view, macro.action_scope).to(device)
        logits, _ = policy(view.to_tensor().unsqueeze(0).to(device))
        logits = logits.masked_fill(~mask.unsqueeze(0), -1e9)[0]
        action = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen))
        actions.append(action)
        result = agent.run_macro(env, belief, action, macro)
        belief = result.belief
        tracker.update(env)
        if result.done:
            break
    row = {"level_idx": k, "solved": int(env.is_solved()), "steps": int(env.steps), "decisions": len(actions),
           "on_target_max": tracker.on_target_max, "first_dead_step": tracker.first_dead_step, "fatal_type": tracker.fatal_type}
    return row, actions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="models/<name>, e.g. ppo_map/5m")
    ap.add_argument("--level-start", type=int, default=5000)
    ap.add_argument("--level-count", type=int, default=400)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--actions-out", type=Path, help="JSON lines: every decision's action per episode")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    needed = args.level_start + args.level_count
    levels = agent.load_boxoban_levels(str(VALID_LEVELS), (needed + 999) // 1000, needed, require_boxes=4)
    run = model_dir(args.model)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    policy = agent.load_policy(cfg, run / "checkpoints" / "final.pt", device).eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    actions_fh = args.actions_out.open("w", encoding="utf-8") if args.actions_out else None
    started, solved = time.perf_counter(), 0
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for k in range(args.level_start, needed):
            row, actions = play(policy, cfg, levels, k, device, args.sample_seed)
            writer.writerow(row)
            handle.flush()
            if actions_fh:
                actions_fh.write(json.dumps({**{f: row[f] for f in ("level_idx", "solved", "steps", "decisions")},
                                             "actions": actions}) + "\n")
                actions_fh.flush()
            solved += row["solved"]
    if actions_fh:
        actions_fh.close()
    print(f"{args.model}: solved {solved}/{args.level_count} [{time.perf_counter() - started:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
