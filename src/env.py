"""Boxoban environment: the 10x10 board, the 7x7 partial view, the Map (BeliefState) and the move/push executors."""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


UNKNOWN = -1


WALL = 0


FLOOR = 1


TARGET = 2


DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


INNER_RANGE = range(1, 9)


INNER_CELLS: List[Tuple[int, int]] = [(r, c) for r in INNER_RANGE for c in INNER_RANGE]


N_INNER_CELLS = len(INNER_CELLS)  # 64


CELL_TO_INNER_IDX: Dict[Tuple[int, int], int] = {
    cell: i for i, cell in enumerate(INNER_CELLS)
}


ACTION_GOTO_OFFSET = 0


ACTION_PUSH_OFFSET = N_INNER_CELLS                # 64


N_GOTO_ACTIONS = N_INNER_CELLS                    # 64


N_PUSH_ACTIONS = N_INNER_CELLS * 4                # 256


N_ACTIONS = N_GOTO_ACTIONS + N_PUSH_ACTIONS       # 320


def in_bounds(pos: Tuple[int, int], h: int = 10, w: int = 10) -> bool:
    r, c = pos
    return 0 <= r < h and 0 <= c < w


def is_inner(pos: Tuple[int, int]) -> bool:
    """Inside the 8x8 inner area, i.e. not on the outer wall ring."""
    r, c = pos
    return 1 <= r <= 8 and 1 <= c <= 8


def action_to_index(kind: str, param: Tuple) -> int:
    if kind == "goto":
        r, c = param
        if not is_inner((r, c)):
            raise ValueError(f"GoTo target {(r, c)} is outside inner 8x8 area")
        return ACTION_GOTO_OFFSET + CELL_TO_INNER_IDX[(r, c)]
    if kind == "push":
        (r, c), d = param
        if not is_inner((r, c)):
            raise ValueError(f"Push box at {(r, c)} is outside inner 8x8 area")
        return ACTION_PUSH_OFFSET + CELL_TO_INNER_IDX[(r, c)] * 4 + d
    raise ValueError(kind)


def index_to_action(idx: int) -> Tuple[str, Tuple]:
    if idx < ACTION_PUSH_OFFSET:
        r, c = INNER_CELLS[idx]
        return "goto", (r, c)
    j = idx - ACTION_PUSH_OFFSET
    inner_idx, d = divmod(j, 4)
    r, c = INNER_CELLS[inner_idx]
    return "push", ((r, c), d)


def load_boxoban_levels(
    levels_dir: str,
    max_level_files: int = 1,
    max_levels: int = 256,
    require_boxes: int = 4,
) -> List[List[str]]:
    """Levels (10 rows each) with require_boxes boxes from the first max_level_files files of a
    boxoban-levels folder, in file order; at most max_levels."""
    files = sorted(p for p in Path(levels_dir).rglob("*") if p.is_file())[:max_level_files]
    if not files:
        raise FileNotFoundError(f"no level files in {levels_dir}")
    levels: List[List[str]] = []
    for fp in files:
        block: List[str] = []
        for line in fp.read_text(encoding="utf-8").splitlines() + [""]:
            if line and set(line) <= set("# .@$+*"):
                block.append(line)
                continue
            if block:
                assert len(block) == 10 and all(len(row) == 10 for row in block), (fp, block)
                if sum(row.count("$") + row.count("*") for row in block) == require_boxes:
                    levels.append(block)
                    if len(levels) >= max_levels:
                        return levels
                block = []
    if not levels:
        raise RuntimeError(f"no {require_boxes}-box levels in {levels_dir}")
    return levels


class BoxobanEnv:
    """Boxoban with a 10x10 board and a 7x7 egocentric partial view."""

    def __init__(
        self,
        levels: List[List[str]],
        view_size: int = 7,  # 5 -> 7
        max_steps: int = 120,
        seed: int = 0,
        solve_bonus: float = 3.0,
    ):
        self.levels = levels
        self.view_size = view_size
        self.radius = view_size // 2
        self.max_steps = max_steps
        self.solve_bonus = float(solve_bonus)
        self.rng = random.Random(seed)

        self.h = 10
        self.w = 10
        self.static = np.zeros((self.h, self.w), dtype=np.int64)
        self.boxes: set[Tuple[int, int]] = set()
        self.player: Tuple[int, int] = (0, 0)
        self.steps = 0
        self.max_on_target = 0
        self.done = False
        self.level_idx = -1

    def reset(self, level_idx: Optional[int] = None) -> Dict:
        if level_idx is None:
            self.level_idx = self.rng.randrange(len(self.levels))
        else:
            self.level_idx = level_idx % len(self.levels)

        level = self.levels[self.level_idx]
        self.static[:] = FLOOR
        self.boxes = set()
        self.player = (0, 0)

        for r in range(self.h):
            for c in range(self.w):
                ch = level[r][c]
                if ch == "#":
                    self.static[r, c] = WALL
                elif ch == ".":
                    self.static[r, c] = TARGET
                elif ch == "$":
                    self.static[r, c] = FLOOR
                    self.boxes.add((r, c))
                elif ch == "*":
                    self.static[r, c] = TARGET
                    self.boxes.add((r, c))
                elif ch == "@":
                    self.static[r, c] = FLOOR
                    self.player = (r, c)
                elif ch == "+":
                    self.static[r, c] = TARGET
                    self.player = (r, c)
                else:
                    self.static[r, c] = FLOOR

        self.steps = 0
        self.done = False
        self.max_on_target = self.boxes_on_target_count()
        return self.get_observation()

    def boxes_on_target_count(self) -> int:
        return sum(1 for b in self.boxes if self.static[b] == TARGET)

    def is_solved(self) -> bool:
        return len(self.boxes) > 0 and all(self.static[b] == TARGET for b in self.boxes)

    def cell_char(self, pos: Tuple[int, int]) -> str:
        if not in_bounds(pos, self.h, self.w):
            return "#"
        if pos == self.player:
            return "+" if self.static[pos] == TARGET else "@"
        if pos in self.boxes:
            return "*" if self.static[pos] == TARGET else "$"
        if self.static[pos] == WALL:
            return "#"
        if self.static[pos] == TARGET:
            return "."
        return " "

    def get_observation(self) -> Dict:
        pr, pc = self.player
        cells = []
        for dr in range(-self.radius, self.radius + 1):
            for dc in range(-self.radius, self.radius + 1):
                r, c = pr + dr, pc + dc
                if in_bounds((r, c), self.h, self.w):
                    cells.append(((r, c), self.cell_char((r, c))))
        return {
            "player": self.player,
            "cells": cells,
            "steps": self.steps,
            "done": self.done,
        }

    def would_push_box(self, direction: int) -> bool:
        dr, dc = DIRS[direction]
        nr, nc = self.player[0] + dr, self.player[1] + dc
        return (nr, nc) in self.boxes

    def step(self, direction: int) -> Tuple[Dict, float, bool, Dict]:
        if self.done:
            return self.get_observation(), 0.0, True, {"status": "done"}

        before = self.boxes_on_target_count()
        status = "moved"

        dr, dc = DIRS[direction]
        pr, pc = self.player
        nxt = (pr + dr, pc + dc)

        if not in_bounds(nxt, self.h, self.w) or self.static[nxt] == WALL:
            status = "blocked_by_wall"
        elif nxt in self.boxes:
            beyond = (nxt[0] + dr, nxt[1] + dc)
            if (
                not in_bounds(beyond, self.h, self.w)
                or self.static[beyond] == WALL
                or beyond in self.boxes
            ):
                status = "blocked_push"
            else:
                self.boxes.remove(nxt)
                self.boxes.add(beyond)
                self.player = nxt
                status = "pushed"
        else:
            self.player = nxt
            status = "moved"

        self.steps += 1
        after = self.boxes_on_target_count()

        reward = 0.0
        delta = after - before
        if delta > 0:
            if after > self.max_on_target:
                reward += 1.0 * delta
                self.max_on_target = after
            else:
                reward += 0.3 * delta
        elif delta < 0:
            reward -= 0.3 * (-delta)

        if self.is_solved():
            self.done = True
            status = "solved"
            reward += self.solve_bonus
        elif self.steps >= self.max_steps:
            self.done = True
            status = "max_steps"

        return self.get_observation(), reward, self.done, {"status": status}


@dataclass
class BeliefState:
    static: np.ndarray              # [H,W], UNKNOWN/WALL/FLOOR/TARGET
    boxes: set                      # known/remembered box positions
    agent: Tuple[int, int]
    steps: int = 0
    max_on_target: int = 0
    done: bool = False

    @classmethod
    def empty(cls, h: int = 10, w: int = 10) -> "BeliefState":
        return cls(
            static=np.full((h, w), UNKNOWN, dtype=np.int64),
            boxes=set(),
            agent=(0, 0),
            steps=0,
            max_on_target=0,
            done=False,
        )

    def copy(self) -> "BeliefState":
        return BeliefState(
            static=self.static.copy(),
            boxes=set(self.boxes),
            agent=self.agent,
            steps=self.steps,
            max_on_target=self.max_on_target,
            done=self.done,
        )

    def update_from_obs(self, obs: Dict) -> None:
        self.agent = obs["player"]
        self.steps = obs.get("steps", self.steps)
        self.done = obs.get("done", self.done)

        observed_positions = set()
        for (r, c), ch in obs["cells"]:
            observed_positions.add((r, c))

            if ch == "#":
                self.static[r, c] = WALL
                self.boxes.discard((r, c))
            elif ch == ".":
                self.static[r, c] = TARGET
                self.boxes.discard((r, c))
            elif ch == "*":
                self.static[r, c] = TARGET
                self.boxes.add((r, c))
            elif ch == "$":
                if self.static[r, c] == UNKNOWN:
                    self.static[r, c] = FLOOR
                self.boxes.add((r, c))
            elif ch == "+":
                self.static[r, c] = TARGET
                self.boxes.discard((r, c))
            elif ch == "@":
                if self.static[r, c] == UNKNOWN:
                    self.static[r, c] = FLOOR
                self.boxes.discard((r, c))
            else:
                if self.static[r, c] == UNKNOWN:
                    self.static[r, c] = FLOOR
                self.boxes.discard((r, c))

        self.max_on_target = max(self.max_on_target, self.boxes_on_target_count())

    def boxes_on_target_count(self) -> int:
        return sum(1 for b in self.boxes if self.static[b] == TARGET)

    def is_known_passable(self, pos: Tuple[int, int]) -> bool:
        if not in_bounds(pos):
            return False
        return self.static[pos] in (FLOOR, TARGET) and pos not in self.boxes

    def is_optimistic_passable(self, pos: Tuple[int, int]) -> bool:
        if not in_bounds(pos):
            return False
        if pos in self.boxes:
            return False
        return self.static[pos] != WALL

    def to_tensor(self) -> torch.Tensor:
        """
        Channels:
          0 unknown
          1 wall
          2 floor
          3 target
          4 box
          5 agent
        """
        x = np.zeros((6, 10, 10), dtype=np.float32)
        x[0] = (self.static == UNKNOWN)
        x[1] = (self.static == WALL)
        x[2] = (self.static == FLOOR)
        x[3] = (self.static == TARGET)
        for r, c in self.boxes:
            if in_bounds((r, c)):
                x[4, r, c] = 1.0
        ar, ac = self.agent
        if in_bounds((ar, ac)):
            x[5, ar, ac] = 1.0
        return torch.from_numpy(x)


def bfs_next_action(
    belief: BeliefState,
    target: Tuple[int, int],
    optimistic: bool,
) -> Optional[int]:
    """First direction of a no-push path to target (optimistic=True: unknown cells are walkable)."""
    start = belief.agent
    if start == target:
        return None

    def passable(p: Tuple[int, int]) -> bool:
        return belief.is_optimistic_passable(p) if optimistic else belief.is_known_passable(p)

    if not in_bounds(target):
        return None
    if not passable(target):
        return None

    q = deque([start])
    parent: Dict[Tuple[int, int], Tuple[Tuple[int, int], int]] = {}
    seen = {start}

    while q:
        p = q.popleft()
        if p == target:
            break
        for d, (dr, dc) in enumerate(DIRS):
            np_ = (p[0] + dr, p[1] + dc)
            if np_ in seen:
                continue
            if not passable(np_):
                continue
            seen.add(np_)
            parent[np_] = (p, d)
            q.append(np_)

    if target not in seen:
        return None

    cur = target
    while parent[cur][0] != start:
        cur = parent[cur][0]
    return parent[cur][1]


def reachable_set(belief: BeliefState) -> set:
    """Cells the agent can reach over known passable cells without pushing."""
    seen = {belief.agent}
    q = deque([belief.agent])
    while q:
        p = q.popleft()
        for dr, dc in DIRS:
            np_ = (p[0] + dr, p[1] + dc)
            if np_ not in seen and belief.is_known_passable(np_):
                seen.add(np_)
                q.append(np_)
    return seen


def valid_push_actions(belief: BeliefState) -> List[Tuple[str, Tuple]]:
    """Pushes known to be safe: known box, stance reachable without pushing, destination known free."""
    reachable = reachable_set(belief)
    out = []
    for box in sorted(belief.boxes):
        br, bc = box
        for d, (dr, dc) in enumerate(DIRS):
            stance = (br - dr, bc - dc)
            dest = (br + dr, bc + dc)
            if not in_bounds(stance) or not in_bounds(dest):
                continue
            if stance not in reachable:
                continue
            if not belief.is_known_passable(dest):
                continue
            out.append(("push", (box, d)))
    return out


@dataclass
class OptionResult:
    belief: BeliefState
    reward: float
    duration: int
    status: str
    done: bool


def execute_goto(
    env: BoxobanEnv,
    belief: BeliefState,
    target: Tuple[int, int],
    max_goto_steps: int = 10,
    macro_cost: float = -0.003,
    goto_no_path_penalty: float = -0.01,
    goto_blocked_penalty: float = 0.0,
    goto_timeout_penalty: float = 0.0,
) -> OptionResult:
    """Move toward target with optimistic BFS on the Map; stops instead of pushing a box."""
    total_reward = float(macro_cost)
    duration = 0

    def endpoint_reward(penalty: float = 0.0) -> float:
        return total_reward + float(penalty)

    for _ in range(max_goto_steps):
        if belief.agent == target:
            return OptionResult(
                belief, endpoint_reward(), max(1, duration), "reached", env.done
            )

        primitive = bfs_next_action(belief, target, optimistic=True)
        if primitive is None:
            if duration == 0:
                status = "no_path"
                penalty = goto_no_path_penalty
            else:
                status = "path_lost_after_reveal"
                penalty = 0.0
            return OptionResult(
                belief, endpoint_reward(penalty), max(1, duration), status, env.done
            )

        if env.would_push_box(primitive):
            obs = env.get_observation()
            belief.update_from_obs(obs)
            return OptionResult(
                belief,
                endpoint_reward(goto_blocked_penalty),
                max(1, duration),
                "blocked_by_box",
                env.done,
            )

        old_pos = env.player
        obs, reward, done, info = env.step(primitive)
        total_reward += float(reward)
        duration += 1
        belief.update_from_obs(obs)

        if done:
            return OptionResult(belief, total_reward, max(1, duration), "done", True)

        if env.player == old_pos and info.get("status") == "blocked_by_wall":
            return OptionResult(
                belief,
                endpoint_reward(goto_blocked_penalty),
                max(1, duration),
                "blocked_by_wall",
                env.done,
            )

    return OptionResult(
        belief,
        endpoint_reward(goto_timeout_penalty),
        max(1, duration),
        "timeout",
        env.done,
    )


def execute_push(
    env: BoxobanEnv,
    belief: BeliefState,
    box: Tuple[int, int],
    direction: int,
    max_stance_steps: int = 20,
    macro_cost: float = -0.003,
    push_blocked_penalty: float = -0.02,
    push_timeout_penalty: float = -0.05,
) -> OptionResult:
    """Walk to the stance on a known no-push path, then push once."""
    dr, dc = DIRS[direction]
    stance = (box[0] - dr, box[1] - dc)
    total_reward = float(macro_cost)
    duration = 0

    def endpoint_reward(penalty: float = 0.0) -> float:
        return total_reward + float(penalty)

    for _ in range(max_stance_steps):
        if belief.agent == stance:
            break
        primitive = bfs_next_action(belief, stance, optimistic=False)
        if primitive is None:
            return OptionResult(
                belief,
                endpoint_reward(push_blocked_penalty),
                max(1, duration),
                "stance_no_path",
                env.done,
            )
        if env.would_push_box(primitive):
            obs = env.get_observation()
            belief.update_from_obs(obs)
            return OptionResult(
                belief,
                endpoint_reward(push_blocked_penalty),
                max(1, duration),
                "stance_blocked_by_box",
                env.done,
            )

        old_pos = env.player
        obs, reward, done, info = env.step(primitive)
        total_reward += float(reward)
        duration += 1
        belief.update_from_obs(obs)

        if done:
            return OptionResult(belief, total_reward, max(1, duration), "done", True)
        if env.player == old_pos and info.get("status") == "blocked_by_wall":
            return OptionResult(
                belief,
                endpoint_reward(push_blocked_penalty),
                max(1, duration),
                "stance_blocked_by_wall",
                env.done,
            )

    if belief.agent != stance:
        return OptionResult(
            belief,
            endpoint_reward(push_timeout_penalty),
            max(1, duration),
            "stance_timeout",
            env.done,
        )

    obs, reward, done, info = env.step(direction)
    total_reward += float(reward)
    duration += 1
    belief.update_from_obs(obs)

    status = info.get("status", "push")
    if status in {"blocked_by_wall", "blocked_push"}:
        total_reward = endpoint_reward(push_blocked_penalty)
    return OptionResult(belief, total_reward, max(1, duration), status, done)


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(ch)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)
