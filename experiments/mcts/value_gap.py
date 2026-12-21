"""MCTS: Q of every root action after MCTS (128 / 512 / 2048 simulations) at the A states of avoidance.py,
next to its one-step value from value_gap_1step.jsonl.

    python -u experiments/mcts/value_gap.py
"""
from __future__ import annotations

import json
import time

import avoidance
from avoidance import HERE, agent, mcts, torch

OUT = HERE / "results" / "value_gap.jsonl"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    policy, cfg, macro, levels = avoidance.load()
    pick, acts, rows, _pool = avoidance.select()
    old = {}
    for x in avoidance.OUT.read_text(encoding="utf-8").splitlines():
        r = json.loads(x)
        if r["start"] == "A" and r["mode"].startswith("one"):
            old[(r["level"], r["sims"])] = r
    _O = [json.loads(x) for x in (HERE / "results" / "value_gap_1step.jsonl").read_text(encoding="utf-8").splitlines()]
    one = {r["level"]: {c["action"]: c for c in r["candidates"]} for r in _O}
    vroot = {r["level"]: r["v_root"] for r in _O}
    started = time.perf_counter()
    with OUT.open("w", encoding="utf-8") as fh:
        for g, e, notice in pick:
            k, fi = e["level"], e["fatal_index"]
            rec = acts[k]
            ppo = rec["actions"][fi]
            for sims in avoidance.SIMS:
                # rebuild the A state exactly as avoidance.py does
                env = agent.BoxobanEnv(levels, view_size=cfg["view_size"], max_steps=cfg["max_steps"],
                                    seed=cfg["seed"] + 20_000, solve_bonus=cfg["solve_bonus"])
                belief = agent.BeliefState.empty()
                belief.update_from_obs(env.reset(level_idx=k))
                for a in rec["actions"][:fi]:
                    belief = agent.run_macro(env, belief, a, macro).belief
                assert env.steps == e["decisions"][fi - 1]["steps_after"], k
                planner = mcts.PlanMCTS(policy, device, cfg, macro, sims, reuse="off")
                action, r = planner.decide(belief, int(env.steps))
                root = planner.table[mcts.belief_key(belief)]
                same = int(action) == old[(k, sims)]["action"]
                edges = []
                for idx, edge in root.edges.items():
                    c = edge.child
                    q = float(planner.q(root, edge)) if (c.expanded or c.done) else None
                    o = one[k].get(int(idx), {})
                    edges.append(dict(action=int(idx), kind=edge.action[0], N=int(edge.N), Q=q, prior=float(edge.prior),
                                      q1=o.get("q1"), shortlist=o.get("shortlist"), alive=o.get("alive"), ppo=int(idx == ppo)))
                out = dict(group=g, level=k, fatal_type=e["fatal_type"], notice_steps=notice, sims=sims,
                           v_hat=float(root.v_hat), V_search=float(root.V), v_root_onestep=vroot[k],
                           action=int(action), ppo_action=int(ppo), same_as_avoidance=int(same), edges=edges)
                fh.write(json.dumps(out) + "\n")
                fh.flush()
                print(f"{g:11s} {k} sims {sims:<5d} chosen {action} (same as avoidance: {same}) "
                      f"[{time.perf_counter() - started:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
