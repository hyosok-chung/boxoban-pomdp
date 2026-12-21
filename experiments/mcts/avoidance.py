"""MCTS: MCTS from the state where PPO + Map 5M made its Deadlock push.

States: 30 Global Deadlocks per notice delay (<= 3 steps, 4-20, 21+ or never) and 30 Local ones, sampled from the
value traces of models/ppo_map/5m (numpy seed 0).  A = right before the push, B = 3 decisions earlier.
  single decision: a fresh tree picks one action (128 / 512 / 2048 simulations), graded with the Solver.
  play to the end: 128 simulations with reuse "reground", from A and from B.

    python -u experiments/mcts/avoidance.py
"""
from __future__ import annotations

import copy
import csv
import gzip
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import torch
import mcts
import ppo as agent
from evaluate import fatal_type
from paths import MODELS, VALID_LEVELS
from solver import Puzzle, Solvability, dead_squares

RUN = MODELS / "ppo_map" / "5m"
SOURCES = [  # (value trace, eval csv, actions) for levels 5000-5399, 5400-5799, 5800-6199, 6200-6599
    (RUN / f"value_trace{p}.jsonl.gz", RUN / f"eval{p}.csv", RUN / f"actions{p}.jsonl") for p in ("", "_5400", "_5800", "_6200")
]
G = {"target_fill", "blocking"}
SIMS = (128, 512, 2048)
MAX_STATES = 300_000
OUT = HERE / "results" / "avoidance.jsonl"


def rewards(ds):
    r, mx, prev = [], 0, 0
    for d in ds:
        a = d["on_target"]
        x = 0.0
        if a > prev:
            x = (a - prev) * (1.0 if a > mx else 0.3)
            mx = max(mx, a)
        elif a < prev:
            x = -0.3 * (prev - a)
        r.append(x)
        prev = a
    return r


def notice_steps(e):
    ds, fi = e["decisions"], e["fatal_index"]
    v = np.array([d["v"] for d in ds])
    va = v + np.concatenate([[0], np.cumsum(rewards(ds))[:-1]])
    s = np.convolve(np.pad(va, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    t = next((j for j in range(fi + 1, len(s)) if s[j] < s[fi] - 0.5), None)
    return None if t is None else ds[t]["steps_after"] - ds[fi]["steps_after"]


def box_set(env):
    return {r * 10 + c for r, c in env.boxes}


def select():
    eps, acts, rows = [], {}, {}
    for crit, csv_path, act_path in SOURCES:
        for line in open(act_path, encoding="utf-8"):
            a = json.loads(line)
            acts[a["level_idx"]] = a
        for r in csv.DictReader(open(csv_path, encoding="utf-8")):
            rows[int(r["level_idx"])] = r
        eps += [json.loads(x) for x in gzip.open(crit, "rt", encoding="utf-8")]
    assert len(eps) == 1600 and len({e["level"] for e in eps}) == 1600
    groups = {"G<=3": [], "G4-20": [], "G21+/never": [], "Local": []}
    for e in eps:
        if e["fatal_index"] is None or e["fatal_index"] < 3 or not e["fatal_type"]:
            continue
        if e["fatal_type"] in G:
            if e["fatal_index"] + 1 >= len(e["decisions"]):
                continue
            n = notice_steps(e)
            g = "G<=3" if n is not None and n <= 3 else "G4-20" if n is not None and n <= 20 else "G21+/never"
            groups[g].append((e, n))
        else:
            groups["Local"].append((e, None))
    rng = np.random.default_rng(0)
    pick = []
    for g, want in (("G<=3", 30), ("G4-20", 30), ("G21+/never", 30), ("Local", 30)):
        L = sorted(groups[g], key=lambda x: x[0]["level"])
        for i in sorted(rng.choice(len(L), size=want, replace=False)):
            pick.append((g, L[i][0], L[i][1]))
    pool = {g: len(v) for g, v in groups.items()}
    return pick, acts, rows, pool


def load():
    """The PPO + Map 5M policy (CPU), its config and macro settings, and the evaluation levels."""
    cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    policy = agent.load_policy(cfg, RUN / "checkpoints" / "final.pt", torch.device("cpu"))
    levels = agent.load_boxoban_levels(str(VALID_LEVELS), 7, 7000, require_boxes=4)
    return policy.eval().requires_grad_(False), cfg, agent.MacroConfig(**cfg["macro_config"]), levels


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    policy, cfg, macro, levels = load()
    pick, acts, rows, pool = select()
    print("pool sizes", pool, flush=True)
    done = set()
    if OUT.exists():
        done = {(json.loads(x)["level"], json.loads(x)["start"], json.loads(x)["mode"]) for x in OUT.read_text(encoding="utf-8").splitlines() if x}
    started = time.perf_counter()
    for g, e, notice in pick:
        k, fi = e["level"], e["fatal_index"]
        rec, row = acts[k], rows[k]
        assert row["fatal_type"] == e["fatal_type"]
        base = Puzzle.from_rows(levels[k])
        dead = dead_squares(base.walls, base.targets)
        solvable = Solvability(base, MAX_STATES)
        for start, d0 in (("A", fi), ("B", fi - 3)):
            # rebuild the start state by replaying PPO's own actions
            env = agent.BoxobanEnv(levels, view_size=cfg["view_size"], max_steps=cfg["max_steps"],
                                seed=cfg["seed"] + 20_000, solve_bonus=cfg["solve_bonus"])
            belief = agent.BeliefState.empty()
            belief.update_from_obs(env.reset(level_idx=k))
            for a in rec["actions"][:d0]:
                belief = agent.run_macro(env, belief, a, macro).belief
            assert d0 == 0 or env.steps == e["decisions"][d0 - 1]["steps_after"], (k, start)
            assert solvable(copy.deepcopy(env, {id(env.levels): env.levels})) is True, (k, start, "start not alive")
            ppo_action = rec["actions"][d0]
            # check the recorded fatal push really kills the level (A)
            if start == "A":
                trial = copy.deepcopy(env, {id(env.levels): env.levels})
                before = box_set(trial)
                agent.run_macro(trial, copy.deepcopy(belief), ppo_action, macro)
                assert solvable(trial) is False, (k, "fatal push not fatal")
                assert fatal_type(base, dead, before, box_set(trial)) == e["fatal_type"], k
            # ---------------- single decisions
            for sims in SIMS:
                if (k, start, f"one{sims}") in done:
                    continue
                planner = mcts.PlanMCTS(policy, device, cfg, macro, sims, reuse="off")
                tick = time.perf_counter()
                action, r = planner.decide(belief, int(env.steps))
                secs = time.perf_counter() - tick
                root = planner.table[mcts.belief_key(belief)]
                trial = copy.deepcopy(env, {id(env.levels): env.levels})
                before = box_set(trial)
                res = agent.run_macro(trial, copy.deepcopy(belief), action, macro)
                alive = True if res.done and trial.is_solved() else solvable(trial)
                kind = ("same as PPO" if action == ppo_action else
                        "safe" if alive is True else f"other deadlock ({fatal_type(base, dead, before, box_set(trial))})"
                        if alive is False else "unknown")
                fatal_edge = root.edges.get(ppo_action)
                q_fatal = one_step = n_fatal = None
                if fatal_edge is not None:
                    n_fatal = fatal_edge.N
                    c = fatal_edge.child
                    if not c.done:
                        v_child = c.v_hat if c.expanded else float(policy(c.belief.to_tensor().unsqueeze(0))[1].item())
                        one_step = fatal_edge.reward + planner.gamma ** fatal_edge.duration * v_child
                    q_fatal = planner.q(root, fatal_edge) if c.expanded or c.done else None
                depth = [s[0] for s in r["sims"]]
                reasons = Counter(s[1] for s in r["sims"])
                out = dict(group=g, level=k, fatal_type=e["fatal_type"], notice_steps=notice, fatal_index=fi, start=start,
                           decision=d0, step=int(env.steps), mode=f"one{sims}", sims=sims, action=int(action),
                           ppo_action=int(ppo_action), chosen=kind, v_root=root.v_hat, V_root=root.V,
                           q_fatal=q_fatal, one_step_fatal=one_step, n_fatal=n_fatal,
                           in_shortlist=int(ppo_action in r["candidates"]),
                           q_chosen=planner.q(root, root.edges[action]), used=r["used"], new_nodes=r["expands"],
                           table=r["table"], depth_max=max(depth) if depth else 0,
                           depth_median=float(np.median(depth)) if depth else 0, reasons=dict(reasons),
                           pv_len=r["pv_len"], pv_pushes=r["pv_pushes"], seconds=secs)
                with OUT.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out) + "\n")
                print(f"{g:11s} {k} {start} one{sims:<5d} {kind:28s} q_fatal={q_fatal} one_step={one_step} "
                      f"nodes={r['expands']} depth_max={out['depth_max']} [{time.perf_counter() - started:.0f}s]", flush=True)
            # ---------------- play to the end (128, reuse reground)
            if (k, start, "play128") in done:
                continue
            planner = mcts.PlanMCTS(policy, device, cfg, macro, 128, reuse="reground")
            play_env = copy.deepcopy(env, {id(env.levels): env.levels})
            b = belief.copy()
            first_dead, ftype, trace, alive_known = None, "", [], True
            tick = time.perf_counter()
            for _ in range(macro.max_macros - d0):
                action, _r = planner.decide(b, int(play_env.steps))
                before = box_set(play_env)
                res = agent.run_macro(play_env, b, action, macro)
                b = res.belief
                trace.append(int(action))
                if alive_known and box_set(play_env) != before and not play_env.is_solved():
                    if solvable(play_env) is False:
                        first_dead, ftype, alive_known = int(play_env.steps), fatal_type(base, dead, before, box_set(play_env)), False
                if res.done:
                    break
            solved = int(play_env.is_solved())
            outcome = "S" if solved else ("G" if ftype in G else "L" if ftype else "T")
            out = dict(group=g, level=k, fatal_type=e["fatal_type"], notice_steps=notice, fatal_index=fi, start=start,
                       decision=d0, step=int(env.steps), mode="play128", outcome=outcome, end_fatal_type=ftype,
                       first_dead_step=first_dead, steps_end=int(play_env.steps), decisions=len(trace),
                       first_action=trace[0], ppo_action=int(ppo_action), first_same_as_ppo=int(trace[0] == ppo_action),
                       solver_calls=solvable.calls, solver_limit=solvable.limit_calls,
                       seconds=time.perf_counter() - tick, actions=trace)
            with OUT.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(out) + "\n")
            print(f"{g:11s} {k} {start} play128 -> {outcome} {ftype} decisions={len(trace)} "
                  f"[{time.perf_counter() - started:.0f}s]", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
