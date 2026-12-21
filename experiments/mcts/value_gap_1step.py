"""MCTS: one-step value q1(a) = r + gamma^d V(s') of every root action at the A states of avoidance.py
(no search), and whether each action keeps the level solvable (Solver, grading only).

    python -u experiments/mcts/value_gap_1step.py
"""
from __future__ import annotations

import copy
import json

import avoidance
from avoidance import HERE, agent, mcts, torch
from solver import Puzzle, Solvability

OUT = HERE / "results" / "value_gap_1step.jsonl"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    policy, cfg, macro, levels = avoidance.load()
    pick, acts, rows, _pool = avoidance.select()
    chosen = {}
    for x in avoidance.OUT.read_text(encoding="utf-8").splitlines():
        r = json.loads(x)
        if r["start"] == "A":
            chosen[(r["level"], r["mode"])] = r
    with OUT.open("w", encoding="utf-8") as fh:
        for g, e, notice in pick:
            k, fi = e["level"], e["fatal_index"]
            rec = acts[k]
            solvable = Solvability(Puzzle.from_rows(levels[k]), avoidance.MAX_STATES)
            env = agent.BoxobanEnv(levels, view_size=cfg["view_size"], max_steps=cfg["max_steps"],
                                seed=cfg["seed"] + 20_000, solve_bonus=cfg["solve_bonus"])
            belief = agent.BeliefState.empty()
            belief.update_from_obs(env.reset(level_idx=k))
            for a in rec["actions"][:fi]:
                belief = agent.run_macro(env, belief, a, macro).belief
            assert env.steps == e["decisions"][fi - 1]["steps_after"]
            ppo = rec["actions"][fi]
            planner = mcts.PlanMCTS(policy, device, cfg, macro, 128, reuse="off")
            key = mcts.belief_key(belief)
            root = mcts.Node(belief.copy(), key)
            planner.table = {key: root}
            planner.expand(root)
            shortlist = [i for i, _a, _p in mcts.one_step_actions(belief, root.probs)]
            shortlist = [i for i in shortlist if i in root.edges]
            cands = []
            for idx, edge in root.edges.items():
                c = edge.child
                v = 0.0 if c.done else float(policy(c.belief.to_tensor().unsqueeze(0))[1].item())
                q1 = edge.reward if c.done else edge.reward + planner.gamma ** edge.duration * v
                trial = copy.deepcopy(env, {id(env.levels): env.levels})
                res = agent.run_macro(trial, copy.deepcopy(belief), idx, macro)
                alive = True if (res.done and trial.is_solved()) else solvable(trial)
                cands.append(dict(action=int(idx), kind=edge.action[0], prior=float(edge.prior), r=float(edge.reward),
                                  d=int(edge.duration), v_after=v, q1=q1, ppo=int(idx == ppo),
                                  shortlist=int(idx in shortlist), alive=alive))
            assert any(c["ppo"] for c in cands), (k, "PPO action not among root edges")
            out = dict(group=g, level=k, fatal_type=e["fatal_type"], notice_steps=notice, v_root=root.v_hat,
                       ppo_action=int(ppo), candidates=cands,
                       mcts={m: chosen[(k, m)]["action"] for m in ("one128", "one512", "one2048")})
            fh.write(json.dumps(out) + "\n")
            print(g, k, len(cands), "candidates", flush=True)


if __name__ == "__main__":
    main()
