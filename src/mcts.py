"""MCTS on a frozen PPO checkpoint: the policy is the prior, the value the leaf value.

Search runs on the Map only (the true level is never read; transition_belief predicts a move / push):
  * nodes are beliefs merged by a transposition table; a solved child is a proven win.
  * V(n) = (kappa * v_hat(n) + N_best * max_a Q(n,a)) / (kappa + N_best),  Q(n,a) = r + gamma^d * V(child).
  * root: the actions are halved by Q until 2 remain; the action is the argmax Q.
  * reuse "reground" keeps the tree between decisions (re-expanded on the real belief, visits at half weight);
    reuse "off" builds a fresh tree every decision.

    python src/mcts.py --model ppo_map/5m --out mcts128.csv [--start 5000 --count 400 --device cpu]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

import ppo as agent
from env import BeliefState, DIRS, bfs_next_action, in_bounds, valid_push_actions
from evaluate import FatalTracker
from paths import VALID_LEVELS, model_dir

REASON = {"expanded": 0, "cycle": 1, "terminal": 2, "timeout": 3, "proven": 4}
FIELDS = ["level_idx", "solved", "steps", "on_target_max", "first_dead_step", "fatal_type"]


# ---------------------------------------------------------------------- belief model
def bfs_path_len(
    belief: BeliefState,
    target: Tuple[int, int],
    optimistic: bool,
) -> Optional[int]:
    start = belief.agent
    if start == target:
        return 0

    def passable(p: Tuple[int, int]) -> bool:
        return belief.is_optimistic_passable(p) if optimistic else belief.is_known_passable(p)

    if not in_bounds(target) or not passable(target):
        return None

    q = deque([(start, 0)])
    seen = {start}
    while q:
        p, dist = q.popleft()
        for dr, dc in DIRS:
            np_ = (p[0] + dr, p[1] + dc)
            if np_ in seen:
                continue
            if not passable(np_):
                continue
            if np_ == target:
                return dist + 1
            seen.add(np_)
            q.append((np_, dist + 1))
    return None


def transition_belief(
    belief: BeliefState,
    action: Tuple[str, Tuple],
    max_goto_steps: int,
    macro_cost: float = -0.003,
    goto_no_path_penalty: float = -0.01,
    goto_timeout_penalty: float = 0.0,
    push_blocked_penalty: float = -0.02,
    solve_bonus: float = 3.0,
    expected_objects: int = 4,
) -> Tuple[BeliefState, float, int, bool]:
    """Predict a move / push on the Map alone: moves go optimistically through unknown cells, pushes are
    only the known-safe ones, and nothing is revealed.
    """
    b = belief.copy()
    kind, param = action

    if kind == "goto":
        target = param
        path_len = bfs_path_len(b, target, optimistic=True)
        if path_len is None:
            return b, float(macro_cost + goto_no_path_penalty), 1, b.done

        duration = min(path_len, max_goto_steps)
        for _ in range(duration):
            primitive = bfs_next_action(b, target, optimistic=True)
            if primitive is None:
                break
            dr, dc = DIRS[primitive]
            nxt = (b.agent[0] + dr, b.agent[1] + dc)
            if not b.is_optimistic_passable(nxt):
                break
            b.agent = nxt
            b.steps += 1
            if b.agent == target:
                break

        reward = float(macro_cost)
        if path_len > max_goto_steps:
            reward += float(goto_timeout_penalty)
        return b, reward, max(1, duration), b.done

    (box, d) = param
    dr, dc = DIRS[d]
    stance = (box[0] - dr, box[1] - dc)
    dest = (box[0] + dr, box[1] + dc)

    if ("push", (box, d)) not in valid_push_actions(b):
        return b, float(macro_cost + push_blocked_penalty), 1, b.done

    stance_len = bfs_path_len(b, stance, optimistic=False)
    duration = (stance_len or 0) + 1
    before = b.boxes_on_target_count()

    b.agent = box
    b.boxes.remove(box)
    b.boxes.add(dest)
    b.steps += duration

    after = b.boxes_on_target_count()
    reward = float(macro_cost)
    delta = after - before
    if delta > 0:
        if after > b.max_on_target:
            reward += 1.0 * delta
            b.max_on_target = after
        else:
            reward += 0.3 * delta
    elif delta < 0:
        reward -= 0.3 * (-delta)

    # every expected box seen and on a target: terminal
    expected = max(1, int(expected_objects))
    solved = len(b.boxes) == expected and after == expected
    if solve_bonus != 0.0 and before < expected and solved:
        reward += float(solve_bonus)
    if solved:
        b.done = True
    return b, reward, max(1, duration), b.done


def belief_key(b) -> bytes:
    """Hash of exactly what the network sees (static categories, boxes, agent) plus max_on_target."""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(b.static).tobytes())
    h.update(repr(sorted(x for x in b.boxes if in_bounds(x))).encode())
    h.update(repr(tuple(b.agent)).encode())
    h.update(bytes([int(b.max_on_target)]))
    return h.digest()


def blend(v_hat: float, best_q: float, n_best: int, kappa: float) -> float:
    return (kappa * v_hat + n_best * best_q) / (kappa + n_best)


def one_step_actions(belief, probs):
    """Candidates of a one-step model: its legal action set, priors = the masked policy renormalized."""
    actions = [(i, agent.index_to_action(i), max(float(probs[i]), 1e-8))
               for i in torch.where(agent.valid_macro_mask(belief, "one-step"))[0].tolist()]
    total = sum(p for _, _, p in actions)
    return [(i, act, p / total) for i, act, p in actions]


class Node:
    __slots__ = ("belief", "key", "v_hat", "V", "probs", "edges", "N", "expanded", "done", "proven")

    def __init__(self, belief, key):
        self.belief, self.key = belief, key
        self.v_hat = self.V = 0.0
        self.probs = None
        self.edges: dict[int, Edge] = {}
        self.N = 0
        self.expanded = False
        self.done = bool(belief.done)  # solved
        self.proven = self.done


class Edge:
    __slots__ = ("idx", "action", "prior", "reward", "duration", "child", "N")

    def __init__(self, idx, action, prior, reward, duration, child):
        self.idx, self.action, self.prior, self.reward, self.duration = idx, action, prior, reward, duration
        self.child, self.N = child, 0


class PlanMCTS:
    kappa, c_puct, visit_decay = 4.0, 1.5, 0.5

    def __init__(self, policy, device, cfg, macro, simulations=128, reuse="reground"):
        assert macro.observation == "belief" and macro.action_scope == "one-step", "MCTS runs on a one-step Map model"
        assert reuse in ("off", "reground")
        self.policy, self.device, self.cfg, self.macro = policy, device, cfg, macro
        self.simulations, self.reuse = simulations, reuse
        self.gamma, self.max_steps = cfg["gamma"], cfg["max_steps"]
        self.table: dict[bytes, Node] = {}
        self.carry: Node | None = None
        self.expands = 0  # node expansions (policy/value network evaluations) so far

    # ------------------------------------------------------------------ model
    def transition(self, belief, action):
        m = self.macro
        return transition_belief(belief, action, m.max_goto_steps, macro_cost=m.macro_cost,
                                    goto_no_path_penalty=m.goto_no_path_penalty,
                                    goto_timeout_penalty=m.goto_timeout_penalty,
                                    push_blocked_penalty=m.push_blocked_penalty,
                                    solve_bonus=self.cfg["solve_bonus"], expected_objects=4)

    @torch.inference_mode()
    def expand(self, node: Node) -> None:
        self.expands += 1
        logits, value = self.policy(node.belief.to_tensor().unsqueeze(0).to(self.device))
        node.probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        node.v_hat = node.V = float(value.item())
        specs = []
        for idx, action, prior in one_step_actions(node.belief, node.probs):
            nb, r, dur, _ = self.transition(node.belief, action)
            specs.append((idx, action, prior, nb, float(r), int(dur), belief_key(nb)))
        keep = [i for i, s in enumerate(specs) if s[6] != node.key] or list(range(len(specs)))
        for i, (idx, action, prior, nb, r, dur, key) in enumerate(specs):
            if i not in keep:
                continue
            child = self.table.get(key)
            if child is None:
                child = Node(nb, key)
                self.table[key] = child
            node.edges[idx] = Edge(idx, action, prior, r, dur, child)
        node.expanded = True
        self.update_value(node)

    # ------------------------------------------------------------------ values
    def q(self, node: Node, e: Edge) -> float:
        c = e.child
        if c.done:
            return e.reward
        if c.expanded:
            return e.reward + self.gamma ** e.duration * c.V
        return node.v_hat  # an unexpanded child starts at the parent's estimate

    def update_value(self, n: Node) -> None:
        if n.done:
            n.V = 0.0
            return
        proven = [self.q(n, e) for e in n.edges.values() if e.child.proven]
        if proven:  # a proven win below is exact
            n.proven, n.V = True, max(proven)
            return
        best_q, n_best = None, 0
        for e in n.edges.values():
            if e.N > 0:
                qv = self.q(n, e)
                if best_q is None or qv > best_q or (qv == best_q and e.N > n_best):
                    best_q, n_best = qv, e.N
        n.V = n.v_hat if best_q is None else blend(n.v_hat, best_q, n_best, self.kappa)

    def select(self, n: Node, banned: set) -> Edge | None:
        edges = {i: e for i, e in n.edges.items() if e.child.key not in banned}
        if not edges:
            return None
        wins = [e for e in edges.values() if e.child.proven]
        if wins:
            return max(wins, key=lambda e: (self.q(n, e), e.prior))
        qs = {i: self.q(n, e) for i, e in edges.items()}
        lo, hi = min(qs.values()), max(qs.values())
        sqrt_n = math.sqrt(max(1, n.N))
        best, score = None, -1e18
        for i, e in edges.items():
            qn = 0.5 if hi - lo <= 1e-8 else (qs[i] - lo) / (hi - lo)
            s = qn + self.c_puct * e.prior * sqrt_n / (1 + e.N)
            if s > score:
                best, score = e, s
        return best

    # ------------------------------------------------------------------ one simulation
    def simulate(self, root: Node, first: Edge, steps0: int) -> list:
        """One simulation from the root through `first`; returns [depth (edges), end reason]."""
        nodes, edges, keys = [root], [], {root.key}
        e, steps = first, steps0
        while True:
            child = e.child
            edges.append(e)
            steps += e.duration
            if child.done:
                reason = "terminal"
                break
            if child.proven:
                reason = "proven"
                break
            if child.key in keys:
                reason = "cycle"
                break
            keys.add(child.key)
            nodes.append(child)
            if steps >= self.max_steps:
                reason = "timeout"
                break
            if not child.expanded:
                self.expand(child)
                reason = "expanded"
                break
            e = self.select(child, keys)
            if e is None:
                reason = "cycle"
                break
        for x in edges:
            x.N += 1
        for n in reversed(nodes):
            n.N += 1
            if n.expanded:
                self.update_value(n)
        return [len(edges), REASON[reason]]

    # ------------------------------------------------------------------ re-grounding
    @torch.inference_mode()
    def reground(self, old_root: Node, belief) -> Node:
        """Replay the carried subtree on the real belief."""
        self.table = {}
        root = Node(belief.copy(), belief_key(belief))
        self.table[root.key] = root
        seen = {id(old_root)}
        queue, order = [(old_root, root)], []
        while queue:
            old, new = queue.pop(0)
            new.N += int(old.N * self.visit_decay)
            if new.done or not old.expanded:
                continue
            if not new.expanded:
                self.expand(new)
                order.append(new)
            for idx, oe in old.edges.items():
                ne = new.edges.get(idx)
                if ne is None:
                    continue
                ne.N += int(oe.N * self.visit_decay)
                if id(oe.child) not in seen and oe.child.expanded and not ne.child.done:
                    seen.add(id(oe.child))
                    queue.append((oe.child, ne.child))
        for _ in range(2):  # graph (merged nodes): two sweeps settle every value
            for n in reversed(order):
                self.update_value(n)
        return root

    # ------------------------------------------------------------------ the plan the tree holds
    def best_edge(self, n: Node):
        edges = [e for e in n.edges.values() if e.N > 0]
        return max(edges, key=lambda e: (self.q(n, e), e.N)) if edges else None

    def principal_variation(self, root: Node) -> dict:
        n, seen, pushes, length = root, {root.key}, 0, 0
        while n.expanded and not n.done:
            e = self.best_edge(n)
            if e is None or e.child.key in seen:
                break
            seen.add(e.child.key)
            length += 1
            pushes += e.action[0] == "push"
            n = e.child
            if n.proven and n.done:
                break
        return {"pv_len": length, "pv_pushes": pushes}

    # ------------------------------------------------------------------ one decision
    def decide(self, belief, steps0: int):
        key = belief_key(belief)
        expands_before = self.expands
        mode = "fresh"
        carry = self.carry if self.reuse != "off" else None
        if carry is not None and carry.expanded and not carry.done:
            if carry.key == key:
                mode, root = "reused", carry
            else:
                mode, root = "regrounded", self.reground(carry, belief)
        if mode == "fresh":
            self.table = {}
            root = Node(belief.copy(), key)
            self.table[key] = root
            self.expand(root)
        shortlist = [i for i, _a, _p in one_step_actions(belief, root.probs)]
        shortlist = [i for i in shortlist if i in root.edges] or list(root.edges)
        active, sims, used = list(shortlist), [], 0
        phases = max(1, math.ceil(math.log2(len(active) / 2)) + 1) if len(active) > 2 else 1
        target = 0
        while used < self.simulations:
            if any(root.edges[i].child.proven for i in active):
                break
            if len(active) <= 2:
                while used < self.simulations:
                    for i in active:
                        if used >= self.simulations:
                            break
                        sims.append(self.simulate(root, root.edges[i], steps0))
                        used += 1
                        if root.edges[i].child.proven:
                            break
                    if any(root.edges[i].child.proven for i in active):
                        break
                break
            share = max(1, (self.simulations - used) // (phases * len(active)))
            target += share
            progressed = True
            while progressed and used < self.simulations:
                progressed = False
                for i in active:
                    if root.edges[i].N < target and used < self.simulations:
                        sims.append(self.simulate(root, root.edges[i], steps0))
                        used += 1
                        progressed = True
            ranked = sorted(active, key=lambda i: (self.q(root, root.edges[i]), root.edges[i].prior), reverse=True)
            active = ranked[:max(2, (len(active) + 1) // 2)]
            phases = max(1, phases - 1)
        wins = [i for i in active if root.edges[i].child.proven]
        action = max(wins or active, key=lambda i: (self.q(root, root.edges[i]), root.edges[i].prior))
        self.carry = root.edges[action].child
        record = {"table": len(self.table), "used": used, "expands": self.expands - expands_before,
                  **self.principal_variation(root), "candidates": shortlist, "sims": sims}
        return action, record


# ---------------------------------------------------------------------- evaluation
@torch.inference_mode()
def episode(policy, cfg, macro, levels, index, device) -> dict:
    env = agent.BoxobanEnv(levels, view_size=cfg["view_size"], max_steps=cfg["max_steps"],
                        seed=cfg["seed"] + 20000, solve_bonus=cfg["solve_bonus"])
    belief = agent.BeliefState.empty()
    belief.update_from_obs(env.reset(level_idx=index))
    tracker = FatalTracker(levels[index], env)
    planner = PlanMCTS(policy, device, cfg, macro)
    for _ in range(macro.max_macros):
        action, _rec = planner.decide(belief, int(env.steps))
        result = agent.run_macro(env, belief, action, macro)
        belief = result.belief
        tracker.update(env)
        if result.done:
            break
    return {"level_idx": index, "solved": int(env.is_solved()), "steps": int(env.steps),
            "on_target_max": tracker.on_target_max, "first_dead_step": tracker.first_dead_step, "fatal_type": tracker.fatal_type}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="ppo_map/5m")
    ap.add_argument("--start", type=int, default=5000)
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    run = model_dir(args.model)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    macro = agent.MacroConfig(**cfg["macro_config"])
    policy = agent.load_policy(cfg, run / "checkpoints" / "final.pt", device).eval().requires_grad_(False)
    needed = args.start + args.count
    levels = agent.load_boxoban_levels(str(VALID_LEVELS), (needed + 999) // 1000, needed, require_boxes=4)
    done = set()  # resume: levels already in the CSV are skipped
    if args.out.exists():
        done = {int(r["level_idx"]) for r in csv.DictReader(args.out.open(encoding="utf-8"))}
    new_file = not done
    with args.out.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for index in range(args.start, needed):
            if index in done:
                continue
            tick = time.perf_counter()
            row = episode(policy, cfg, macro, levels, index, device)
            writer.writerow(row)
            handle.flush()
            print(f"level {index} solved={row['solved']} steps={row['steps']} fatal={row['fatal_type'] or '-'} "
                  f"[{time.perf_counter() - tick:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
