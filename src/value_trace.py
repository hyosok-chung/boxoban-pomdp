"""Value at every decision of recorded episodes (models/<model>/value_trace.jsonl.gz).

Replays an evaluate.py run (its eval CSV and actions JSONL) with the same checkpoint.

    python src/value_trace.py --model ppo_map/5m --csv eval.csv --actions actions.jsonl --out value_trace.jsonl.gz
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import ppo as agent
from env import UNKNOWN
from paths import VALID_LEVELS, model_dir


@torch.no_grad()
def replay(policy, cfg, levels, k: int, actions: list[int], first_dead_step, device) -> dict:
    macro = agent.MacroConfig(**cfg["macro_config"])
    env = agent.BoxobanEnv(levels, view_size=cfg["view_size"], max_steps=cfg["max_steps"],
                        seed=cfg["seed"] + 20_000, solve_bonus=cfg["solve_bonus"])
    belief = agent.BeliefState.empty()
    belief.update_from_obs(env.reset(level_idx=k))
    out = []
    for a in actions:
        view = agent.policy_view(SimpleNamespace(belief=belief, env=env), macro.observation)
        _logits, value = policy(view.to_tensor().unsqueeze(0).to(device))
        rec = {"v": float(value[0]), "kind": agent.index_to_action(a)[0], "unknown": int((belief.static == UNKNOWN).sum())}
        result = agent.run_macro(env, belief, a, macro)
        belief = result.belief
        rec["steps_after"] = int(env.steps)
        rec["on_target"] = env.boxes_on_target_count()
        rec["alive_after"] = first_dead_step is None or env.steps < first_dead_step
        out.append(rec)
        if result.done:
            break
    return {"decisions": out, "steps": int(env.steps), "solved": int(env.is_solved())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="models/<name>, e.g. ppo_map/5m")
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--actions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    run = model_dir(args.model)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    policy = agent.load_policy(cfg, run / "checkpoints" / "final.pt", device).eval()
    rows = {int(r["level_idx"]): r for r in csv.DictReader(args.csv.open(encoding="utf-8"))}
    acts = [json.loads(x) for x in args.actions.read_text(encoding="utf-8").splitlines() if x]
    needed = max(r["level_idx"] for r in acts) + 1
    levels = agent.load_boxoban_levels(str(VALID_LEVELS), (needed + 999) // 1000, needed, require_boxes=4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as fh:
        for rec in acts:
            k = rec["level_idx"]
            row = rows[k]
            fd = int(row["first_dead_step"]) if row["first_dead_step"] not in ("", None) else None
            ep = replay(policy, cfg, levels, k, rec["actions"], fd, device)
            assert (ep["steps"], ep["solved"], len(ep["decisions"])) == (rec["steps"], rec["solved"], rec["decisions"]), k
            fatal = next((i for i, d in enumerate(ep["decisions"]) if not d["alive_after"]), None)
            fh.write(json.dumps({"level": k, "fatal_type": row["fatal_type"], "fatal_index": fatal, **ep}) + "\n")
    print(f"{args.model}: {len(acts)} episodes -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
