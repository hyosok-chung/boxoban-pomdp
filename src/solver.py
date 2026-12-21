"""Exact Sokoban solver for 10x10 Boxoban levels (full map known): breadth-first search over push states.

Used only to grade episodes (whether a state is still solvable); the policies never see it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

H = W = 10
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # U D L R, same order as the agent code
STEP = [-W, W, -1, 1]


def idx(r: int, c: int) -> int:
    return r * W + c


@dataclass(frozen=True)
class Puzzle:
    walls: frozenset
    targets: frozenset
    boxes: Tuple[int, ...]
    player: int

    @classmethod
    def from_rows(cls, rows: Sequence[str]) -> "Puzzle":
        walls, targets, boxes, player = set(), set(), [], None
        for r in range(H):
            for c in range(W):
                ch = rows[r][c] if c < len(rows[r]) else " "
                i = idx(r, c)
                if ch == "#":
                    walls.add(i)
                if ch in ".*+":
                    targets.add(i)
                if ch in "$*":
                    boxes.append(i)
                if ch in "@+":
                    player = i
        if player is None:
            raise ValueError("Level has no player")
        return cls(frozenset(walls), frozenset(targets), tuple(sorted(boxes)), player)

    def with_state(self, boxes: Iterable[int], player: int) -> "Puzzle":
        return Puzzle(self.walls, self.targets, tuple(sorted(boxes)), player)


def _in_bounds(i: int, d: int) -> bool:
    r, c = divmod(i, W)
    dr, dc = DIRS[d]
    return 0 <= r + dr < H and 0 <= c + dc < W


def neighbor(i: int, d: int) -> Optional[int]:
    return i + STEP[d] if _in_bounds(i, d) else None


def dead_squares(walls: frozenset, targets: frozenset) -> frozenset:
    """Cells from which a single box can never be pushed onto any target."""
    alive = set(targets)
    queue = deque(targets)
    while queue:
        cell = queue.popleft()
        for d in range(4):
            back = (d ^ 1)  # opposite direction: U<->D, L<->R
            prev = neighbor(cell, back)
            if prev is None or prev in walls or prev in alive:
                continue
            stand = neighbor(prev, back)
            if stand is None or stand in walls:
                continue
            alive.add(prev)
            queue.append(prev)
    floor = {i for i in range(H * W) if i not in walls}
    return frozenset(floor - alive)


_COL0 = sum(1 << idx(r, 0) for r in range(H))
_COL9 = sum(1 << idx(r, W - 1) for r in range(H))
_ALL = (1 << (H * W)) - 1


def _region_mask(free: int, start: int) -> int:
    """Flood fill on a 100-bit board: cells reachable from `start` inside `free`."""
    region = 1 << start
    while True:
        grown = region | (
            ((region << W) | (region >> W)
             | ((region & ~_COL9) << 1) | ((region & ~_COL0) >> 1)) & free
        )
        grown &= _ALL
        if grown == region:
            return region
        region = grown


def _lowest(mask: int) -> int:
    return (mask & -mask).bit_length() - 1


def solve(puzzle: Puzzle, max_states: int = 300_000) -> Optional[bool]:
    """Can every box be pushed onto a target?  True / False, or None when max_states states were stored
    without a verdict.  Fewer boxes than targets is allowed.
    """
    walls, targets = puzzle.walls, puzzle.targets
    if len(puzzle.boxes) > len(targets):
        raise ValueError("More boxes than targets")
    dead = dead_squares(walls, targets)
    if any(b in dead for b in puzzle.boxes):
        return False
    open_mask = _ALL & ~sum(1 << w for w in walls)
    box_mask0 = sum(1 << b for b in puzzle.boxes)
    region = _region_mask(open_mask & ~box_mask0, puzzle.player)
    start = (puzzle.boxes, _lowest(region))
    if all(b in targets for b in puzzle.boxes):
        return True
    seen = {start}
    frontier = deque([(start, region)])
    while frontier:
        (boxes, _canon), region = frontier.popleft()
        box_set = set(boxes)
        box_mask = sum(1 << b for b in boxes)
        for box in boxes:
            for d in range(4):
                stand = neighbor(box, d ^ 1)
                dest = neighbor(box, d)
                if stand is None or dest is None or not (region >> stand) & 1:
                    continue
                if dest in walls or dest in box_set or dest in dead:
                    continue
                new_boxes = tuple(sorted([b for b in boxes if b != box] + [dest]))
                new_mask = (box_mask & ~(1 << box)) | (1 << dest)
                new_region = _region_mask(open_mask & ~new_mask, box)
                key = (new_boxes, _lowest(new_region))
                if key in seen:
                    continue
                seen.add(key)
                if all(b in targets for b in new_boxes):
                    return True
                if len(seen) >= max_states:
                    return None
                frontier.append((key, new_region))
    return False


class Solvability:
    """Cached solver verdicts for the states of one level (True / False / None = state limit).

    Callers treat None as "not proven unsolvable"; limit_calls counts those states."""

    def __init__(self, base: Puzzle, max_states: int = 300_000):
        self.base, self.max_states = base, max_states
        self.cache: dict = {}
        self.calls = 0
        self.limit_calls = 0

    def __call__(self, env) -> Optional[bool]:
        if env.is_solved():
            return True
        key = (tuple(sorted(r * 10 + c for r, c in env.boxes)), env.player[0] * 10 + env.player[1])
        if key not in self.cache:
            result = solve(self.base.with_state(*key), self.max_states)
            self.calls += 1
            self.limit_calls += result is None
            self.cache[key] = result
        return self.cache[key]
