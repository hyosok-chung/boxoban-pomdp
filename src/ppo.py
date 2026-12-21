"""PPO actor-critic for partially observable Boxoban: network, training and loading. Environment: env.py.

  --observation     map (default) | view (latest 7x7 view only) | full (whole board)
  --action-scope    step (one move or push per decision, default) | macro (move to a cell / push, executed with BFS)
  --gae-lambda      0.95 (default) | 1.0
  --gae-decay       per-step (lambda^d for a decision of d steps, default) | per-decision (lambda once per decision)
  --one-step-macro  macro actions that last one primitive step

The command of every model is in models/README.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from paths import REPO, TRAIN_LEVELS, VALID_LEVELS
from env import (
    N_ACTIONS,
    DIRS,
    INNER_CELLS,
    WALL,
    BeliefState,
    BoxobanEnv,
    OptionResult,
    ResBlock,
    action_to_index,
    bfs_next_action,
    execute_goto,
    execute_push,
    index_to_action,
    is_inner,
    load_boxoban_levels,
    valid_push_actions,
)


# --observation full: sees the whole 10x10 board from any cell
FULL_VIEW_SIZE = 19


@dataclass
class MacroConfig:
    max_goto_steps: int = 10
    max_macros: int = 120
    macro_cost: float = -0.003
    goto_no_path_penalty: float = -0.01
    goto_blocked_penalty: float = 0.0
    goto_timeout_penalty: float = 0.0
    push_blocked_penalty: float = -0.02
    push_timeout_penalty: float = -0.05
    # "one-step": every decision moves or pushes once; "macro": move to a cell / push.
    action_scope: str = "one-step"
    # "belief" (map) feeds the accumulated map; "current" (view) only the latest 7x7 view; "full" the whole board.
    observation: str = "belief"
    # 1-step Macro: a push decision away from the stance takes one BFS step toward it (moves: max_goto_steps 1).
    one_step_push: bool = False


@dataclass
class Transition:
    obs: torch.Tensor
    action_mask: torch.Tensor
    action: int
    old_log_prob: float
    value: float
    next_value: float
    reward: float
    duration: int
    terminated: bool
    advantage: float = 0.0
    return_: float = 0.0


@dataclass
class EpisodeResult:
    transitions: List[Transition]
    solved: bool
    reward: float
    primitive_steps: int
    charged_steps: int
    macro_steps: int
    goto_count: int
    push_count: int
    boxes_on_target_max: int


class MapPolicy(nn.Module):
    """Convolutional torso with a PPO actor (per-cell logits) and a critic (pooled features -> V)."""

    def __init__(self, in_channels: int = 6, hidden: int = 96, n_res_blocks: int = 4):
        super().__init__()
        self.hidden = hidden
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden) for _ in range(n_res_blocks)])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.value_mlp = nn.Sequential(nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))
        self.goto_head = nn.Conv2d(hidden, 1, 1)   # move: one logit per cell
        self.push_head = nn.Conv2d(hidden, 4, 1)   # push: one logit per cell and direction

        nn.init.orthogonal_(self.value_mlp[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_mlp[-1].bias)
        nn.init.orthogonal_(self.goto_head.weight, gain=0.01)
        nn.init.zeros_(self.goto_head.bias)
        nn.init.orthogonal_(self.push_head.weight, gain=0.01)
        nn.init.zeros_(self.push_head.bias)

    def forward(self, obs: torch.Tensor):
        """(logits over the 320 actions, before the legal-action mask; value)."""
        features = self.blocks(self.stem(obs))
        pooled = self.pool(features).flatten(1)
        return self._heads(features, pooled)

    def _heads(self, features: torch.Tensor, pooled: torch.Tensor):
        value = self.value_mlp(pooled).squeeze(-1)
        goto_logits = self.goto_head(features).squeeze(1)[:, 1:9, 1:9]
        push_logits = self.push_head(features)[:, :, 1:9, 1:9]
        logits = torch.cat(
            [
                goto_logits.reshape(features.size(0), -1),
                push_logits.permute(0, 2, 3, 1).reshape(features.size(0), -1),
            ],
            dim=1,
        )
        return logits, value

    def evaluate_actions(self, observations: torch.Tensor, action_masks: torch.Tensor, actions: torch.Tensor):
        """Log-probabilities, entropies and values of a (batch, time) block of stored decisions for PPO."""
        batch, steps = observations.shape[:2]
        features = self.blocks(self.stem(observations.flatten(0, 1)))
        pooled = self.pool(features).flatten(1)
        logits, values = self._heads(features, pooled)
        logits = logits.masked_fill(~action_masks.flatten(0, 1), -1e9)
        distribution = Categorical(logits=logits)
        return (
            distribution.log_prob(actions.flatten()).view(batch, steps),
            distribution.entropy().view(batch, steps),
            values.view(batch, steps),
        )


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def policy_view(slot: "EpisodeSlot", observation: str) -> BeliefState:
    """What the network and the legal-action mask see: the Map (belief / full) or the latest 7x7 view (current)."""
    if observation in ("belief", "full"):
        return slot.belief
    view = BeliefState.empty()
    view.update_from_obs(slot.env.get_observation())
    return view


def valid_macro_mask(belief: BeliefState, action_scope: str = "one-step") -> torch.Tensor:
    """Legal move targets plus conservative pushes.

    ``macro``: a move may target every inner cell except the agent, known walls and known boxes, plus every
    known-safe push.  ``one-step``: a move only to a neighboring cell that is not a known wall or box, and only
    the known-safe pushes whose stance is the agent's own cell.
    """
    mask = torch.zeros(N_ACTIONS, dtype=torch.bool)
    if action_scope == "one-step":
        agent_row, agent_column = belief.agent
        for delta_row, delta_column in DIRS:
            cell = (agent_row + delta_row, agent_column + delta_column)
            if is_inner(cell) and belief.static[cell] != WALL and cell not in belief.boxes:
                mask[action_to_index("goto", cell)] = True
        for action in valid_push_actions(belief):
            box, direction = action[1]
            delta_row, delta_column = DIRS[direction]
            if (box[0] - delta_row, box[1] - delta_column) == belief.agent:
                mask[action_to_index(*action)] = True
        if not bool(mask.any()):
            # no legal action: stay in place
            mask[action_to_index("goto", belief.agent)] = True
        return mask
    if action_scope != "macro":
        raise ValueError(f"Unknown action_scope: {action_scope}")
    for idx, cell in enumerate(INNER_CELLS):
        if cell != belief.agent and belief.static[cell] != WALL and cell not in belief.boxes:
            mask[idx] = True
    for action in valid_push_actions(belief):
        mask[action_to_index(*action)] = True
    if not bool(mask.any()):
        mask[next(idx for idx, cell in enumerate(INNER_CELLS) if cell != belief.agent)] = True
    return mask


def run_macro(
    env: BoxobanEnv,
    belief: BeliefState,
    action_idx: int,
    config: MacroConfig,
):
    kind, parameter = index_to_action(action_idx)
    if kind == "goto":
        return execute_goto(
            env,
            belief,
            parameter,
            max_goto_steps=config.max_goto_steps,
            macro_cost=config.macro_cost,
            goto_no_path_penalty=config.goto_no_path_penalty,
            goto_blocked_penalty=config.goto_blocked_penalty,
            goto_timeout_penalty=config.goto_timeout_penalty,
        )
    box, direction = parameter
    return (execute_push_one_step if config.one_step_push else execute_push)(
        env,
        belief,
        box,
        direction,
        macro_cost=config.macro_cost,
        push_blocked_penalty=config.push_blocked_penalty,
        push_timeout_penalty=config.push_timeout_penalty,
    )


def execute_push_one_step(env, belief, box, direction, macro_cost: float = -0.003,
                          push_blocked_penalty: float = -0.02, push_timeout_penalty: float = -0.05) -> OptionResult:
    """1-step Macro push: at the stance, push as execute_push does; otherwise one no-push BFS step toward the
    stance, without penalty.  Failures (no path, a box or wall in the way) cost push_blocked_penalty."""
    dr, dc = DIRS[direction]
    stance = (box[0] - dr, box[1] - dc)
    if belief.agent == stance:
        return execute_push(env, belief, box, direction, macro_cost=macro_cost,
                            push_blocked_penalty=push_blocked_penalty, push_timeout_penalty=push_timeout_penalty)
    total = float(macro_cost)
    primitive = bfs_next_action(belief, stance, optimistic=False)
    if primitive is None:
        return OptionResult(belief, total + float(push_blocked_penalty), 1, "stance_no_path", env.done)
    if env.would_push_box(primitive):
        belief.update_from_obs(env.get_observation())
        return OptionResult(belief, total + float(push_blocked_penalty), 1, "stance_blocked_by_box", env.done)
    old_pos = env.player
    obs, reward, done, info = env.step(primitive)
    total += float(reward)
    belief.update_from_obs(obs)
    if done:
        return OptionResult(belief, total, 1, "done", True)
    if env.player == old_pos and info.get("status") == "blocked_by_wall":
        return OptionResult(belief, total + float(push_blocked_penalty), 1, "stance_blocked_by_wall", env.done)
    return OptionResult(belief, total, 1, "stance_step", env.done)


def finish_gae(
    transitions: List[Transition],
    gamma: float,
    gae_lambda: float,
    per_decision: bool = False,
) -> None:
    """Semi-Markov GAE: a decision lasting d steps is discounted by gamma^d and decays the trace by lambda^d
    (per_decision: by lambda once per decision)."""
    next_advantage = 0.0
    for transition in reversed(transitions):
        continuation = 0.0 if transition.terminated else 1.0
        discount = gamma ** max(1, transition.duration)
        delta = (
            transition.reward
            + continuation * discount * transition.next_value
            - transition.value
        )
        decay = gae_lambda if per_decision else gae_lambda ** max(1, transition.duration)
        transition.advantage = delta + continuation * discount * decay * next_advantage
        transition.return_ = transition.advantage + transition.value
        next_advantage = transition.advantage


@dataclass
class EpisodeSlot:
    """One environment's in-progress episode inside a batched collection."""

    env: BoxobanEnv
    belief: BeliefState
    transitions: List[Transition] = field(default_factory=list)
    total_reward: float = 0.0
    charged_steps: int = 0
    goto_count: int = 0
    push_count: int = 0
    boxes_max: int = 0


@torch.no_grad()
def collect_episodes(
    envs: Sequence[BoxobanEnv],
    policy: MapPolicy,
    device: torch.device,
    config: MacroConfig,
    gamma: float,
    gae_lambda: float,
    gae_per_decision: bool = False,
    deterministic: bool = False,
    rollout_steps: Optional[int] = None,
    level_indices: Optional[Sequence[int]] = None,
) -> List[EpisodeResult]:
    """Play episodes on several environments with one batched forward per decision.

    Training: new episodes start while the step budget rollout_steps lasts.  Evaluation: every level in
    level_indices is played once.
    """
    if (rollout_steps is None) == (level_indices is None):
        raise ValueError("Pass exactly one of rollout_steps or level_indices.")
    policy.eval()
    pending_levels = deque(level_indices or [])
    slots: List[Optional[EpisodeSlot]] = [None] * len(envs)
    episodes: List[EpisodeResult] = []
    finished_charged = 0

    def start(slot_idx: int) -> None:
        if rollout_steps is not None:
            running = sum(slot.charged_steps for slot in slots if slot is not None)
            if finished_charged + running >= rollout_steps:
                return
            level_idx = None
        elif pending_levels:
            level_idx = pending_levels.popleft()
        else:
            return
        env = envs[slot_idx]
        observation = env.reset(level_idx=level_idx)
        belief = BeliefState.empty()
        belief.update_from_obs(observation)
        slots[slot_idx] = EpisodeSlot(
            env=env, belief=belief, boxes_max=env.boxes_on_target_count()
        )

    def finish(slot_idx: int) -> None:
        nonlocal finished_charged
        slot = slots[slot_idx]
        slots[slot_idx] = None
        transitions = slot.transitions
        for current, following in zip(transitions, transitions[1:]):
            current.next_value = following.value
        if not transitions[-1].terminated:
            next_obs = policy_view(slot, config.observation).to_tensor().unsqueeze(0).to(device)
            _, bootstrap_value = policy(next_obs)
            transitions[-1].next_value = float(bootstrap_value.item())
        finish_gae(transitions, gamma, gae_lambda, gae_per_decision)
        finished_charged += slot.charged_steps
        episodes.append(
            EpisodeResult(
                transitions=transitions,
                solved=slot.env.is_solved(),
                reward=slot.total_reward,
                primitive_steps=int(slot.env.steps),
                charged_steps=slot.charged_steps,
                macro_steps=len(transitions),
                goto_count=slot.goto_count,
                push_count=slot.push_count,
                boxes_on_target_max=slot.boxes_max,
            )
        )

    for slot_idx in range(len(envs)):
        start(slot_idx)

    while True:
        active = [idx for idx, slot in enumerate(slots) if slot is not None]
        if not active:
            break
        views = [policy_view(slots[idx], config.observation) for idx in active]
        observations = torch.stack([view.to_tensor() for view in views])
        action_masks = torch.stack(
            [valid_macro_mask(view, config.action_scope) for view in views]
        )

        logits, values = policy(observations.to(device))
        masked_logits = logits.masked_fill(~action_masks.to(device), -1e9)
        distribution = Categorical(logits=masked_logits)
        actions = (
            masked_logits.argmax(dim=-1)
            if deterministic
            else distribution.sample()
        )
        log_probs = distribution.log_prob(actions)

        action_list = actions.tolist()
        log_prob_list = log_probs.tolist()
        value_list = values.tolist()

        for row, slot_idx in enumerate(active):
            slot = slots[slot_idx]
            action_idx = action_list[row]
            kind, _ = index_to_action(action_idx)
            slot.goto_count += int(kind == "goto")
            slot.push_count += int(kind == "push")
            result = run_macro(slot.env, slot.belief, action_idx, config)
            slot.belief = result.belief
            duration = max(1, int(result.duration))
            slot.charged_steps += duration
            reward = float(result.reward)
            slot.total_reward += reward
            slot.boxes_max = max(slot.boxes_max, slot.env.boxes_on_target_count())

            slot.transitions.append(
                Transition(
                    obs=observations[row],
                    action_mask=action_masks[row],
                    action=action_idx,
                    old_log_prob=log_prob_list[row],
                    value=value_list[row],
                    next_value=0.0,
                    reward=reward,
                    duration=duration,
                    terminated=bool(result.done),
                )
            )
            if result.done or len(slot.transitions) >= config.max_macros:
                finish(slot_idx)
                start(slot_idx)

    return episodes


@torch.no_grad()
def refresh_batchnorm_stats(
    policy: MapPolicy,
    episodes: Sequence[EpisodeResult],
    device: torch.device,
    batch_size: int = 256,
) -> None:
    """After the update, pass the rollout's maps through the torso in train mode to update the BatchNorm statistics."""
    observations = torch.stack(
        [transition.obs for episode in episodes for transition in episode.transitions]
    )
    order = torch.randperm(observations.size(0))
    policy.train()
    for start in range(0, observations.size(0), batch_size):
        batch = observations[order[start : start + batch_size]].to(device)
        policy.blocks(policy.stem(batch))
    policy.eval()


def chunk_rollout(
    episodes: Sequence[EpisodeResult],
    chunk_length: int,
) -> Dict[str, torch.Tensor]:
    """Cut every episode into chunks of chunk_length decisions (padded) and normalize advantages per rollout."""
    real_transitions = [t for episode in episodes for t in episode.transitions]
    advantages = np.asarray([t.advantage for t in real_transitions], dtype=np.float32)
    advantage_mean = float(advantages.mean()) if len(advantages) else 0.0
    advantage_std = float(advantages.std()) if len(advantages) else 1.0

    chunks: List[List[Optional[Transition]]] = []
    for episode in episodes:
        transitions = episode.transitions
        for start in range(0, len(transitions), chunk_length):
            chunk: List[Optional[Transition]] = list(
                transitions[start : start + chunk_length]
            )
            chunk.extend([None] * (chunk_length - len(chunk)))
            chunks.append(chunk)

    if not chunks:
        raise RuntimeError("Rollout did not produce any policy transitions.")

    batch_size = len(chunks)
    action_count = real_transitions[0].action_mask.numel()
    observations = torch.zeros(batch_size, chunk_length, 6, 10, 10)
    action_masks = torch.zeros(batch_size, chunk_length, action_count, dtype=torch.bool)
    actions = torch.zeros(batch_size, chunk_length, dtype=torch.long)
    old_log_probs = torch.zeros(batch_size, chunk_length)
    old_values = torch.zeros(batch_size, chunk_length)
    returns = torch.zeros(batch_size, chunk_length)
    normalized_advantages = torch.zeros(batch_size, chunk_length)
    valid = torch.zeros(batch_size, chunk_length)

    for chunk_idx, chunk in enumerate(chunks):
        for time_idx, transition in enumerate(chunk):
            if transition is None:
                action_masks[chunk_idx, time_idx, 0] = True
                continue
            observations[chunk_idx, time_idx] = transition.obs
            action_masks[chunk_idx, time_idx] = transition.action_mask
            actions[chunk_idx, time_idx] = transition.action
            old_log_probs[chunk_idx, time_idx] = transition.old_log_prob
            old_values[chunk_idx, time_idx] = transition.value
            returns[chunk_idx, time_idx] = transition.return_
            normalized_advantages[chunk_idx, time_idx] = (
                transition.advantage - advantage_mean
            ) / (advantage_std + 1e-8)
            valid[chunk_idx, time_idx] = 1.0

    return {
        "observations": observations,
        "action_masks": action_masks,
        "actions": actions,
        "old_log_probs": old_log_probs,
        "old_values": old_values,
        "returns": returns,
        "advantages": normalized_advantages,
        "valid": valid,
    }


def ppo_update(
    policy: MapPolicy,
    optimizer: torch.optim.Optimizer,
    episodes: Sequence[EpisodeResult],
    device: torch.device,
    chunk_length: int,
    minibatch_steps: int,
    epochs: int,
    clip_coef: float,
    value_coef: float,
    entropy_coef: float,
    max_grad_norm: float,
    target_kl: Optional[float],
) -> Dict[str, float]:
    """Clipped PPO: policy loss + value_coef * clipped value loss - entropy_coef * entropy, over valid steps."""
    data = chunk_rollout(episodes, chunk_length)
    num_chunks = data["observations"].size(0)
    chunks_per_minibatch = max(1, minibatch_steps // chunk_length)
    metric_rows = []
    stop_for_kl = False
    # BatchNorm stays in eval mode during the update (statistics: refresh_batchnorm_stats)
    policy.eval()

    for _ in range(epochs):
        permutation = torch.randperm(num_chunks)
        for start in range(0, num_chunks, chunks_per_minibatch):
            indices = permutation[start : start + chunks_per_minibatch]
            observations = data["observations"][indices].to(device)
            action_masks = data["action_masks"][indices].to(device)
            actions = data["actions"][indices].to(device)
            old_log_probs = data["old_log_probs"][indices].to(device)
            old_values = data["old_values"][indices].to(device)
            returns = data["returns"][indices].to(device)
            advantages = data["advantages"][indices].to(device)
            valid = data["valid"][indices].to(device)
            valid_count = valid.sum().clamp_min(1.0)

            new_log_probs, entropies, values = policy.evaluate_actions(observations, action_masks, actions)
            log_ratio = new_log_probs - old_log_probs
            ratio = log_ratio.exp()
            unclipped = -advantages * ratio
            clipped = -advantages * torch.clamp(
                ratio, 1.0 - clip_coef, 1.0 + clip_coef
            )
            policy_loss = (torch.maximum(unclipped, clipped) * valid).sum() / valid_count

            value_loss_unclipped = (values - returns).pow(2)
            value_clipped = old_values + torch.clamp(
                values - old_values, -clip_coef, clip_coef
            )
            value_loss_clipped = (value_clipped - returns).pow(2)
            value_loss_unclipped = torch.maximum(
                value_loss_unclipped, value_loss_clipped
            )
            value_loss = (value_loss_unclipped * valid).sum() / (2.0 * valid_count)
            entropy = (entropies * valid).sum() / valid_count
            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = (((ratio - 1.0) - log_ratio) * valid).sum() / valid_count
                clip_fraction = (
                    ((ratio - 1.0).abs() > clip_coef).float() * valid
                ).sum() / valid_count
            metric_rows.append(
                {
                    "loss": float(loss.item()),
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "entropy": float(entropy.item()),
                    "approx_kl": float(approx_kl.item()),
                    "clip_fraction": float(clip_fraction.item()),
                    "grad_norm": float(grad_norm),
                }
            )
            if target_kl is not None and float(approx_kl) > target_kl:
                stop_for_kl = True
                break
        if stop_for_kl:
            break

    summary = {
        key: float(np.mean([row[key] for row in metric_rows]))
        for key in metric_rows[0]
    }
    summary["minibatch_updates"] = len(metric_rows)
    return summary


@torch.no_grad()
def evaluate_policy(
    levels: Sequence[List[str]],
    policy: MapPolicy,
    device: torch.device,
    config: MacroConfig,
    view_size: int,
    max_steps: int,
    solve_bonus: float,
    seed: int,
    offset: int,
    episodes: int,
    num_envs: int,
) -> Dict[str, float]:
    level_indices = range(offset, min(len(levels), offset + episodes))
    if not level_indices:
        raise ValueError("Evaluation slice is empty; check offset and episode count.")
    envs = [
        BoxobanEnv(
            list(levels),
            view_size=view_size,
            max_steps=max_steps,
            seed=seed,
            solve_bonus=solve_bonus,
        )
        for _ in range(min(num_envs, len(level_indices)))
    ]
    results = collect_episodes(
        envs,
        policy,
        device,
        config,
        gamma=0.99,
        gae_lambda=0.95,
        deterministic=True,
        level_indices=level_indices,
    )
    solved = sum(result.solved for result in results)
    return {
        "episodes": len(results),
        "solved": solved,
        "success_rate": solved / len(results),
        "reward_mean": float(np.mean([r.reward for r in results])),
        "primitive_steps_mean": float(np.mean([r.primitive_steps for r in results])),
        "macro_steps_mean": float(np.mean([r.macro_steps for r in results])),
        "boxes_on_target_max_mean": float(
            np.mean([r.boxes_on_target_max for r in results])
        ),
    }


def append_csv(path: Path, row: Dict, fieldnames: Sequence[str]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(
    path: Path,
    policy: MapPolicy,
    optimizer: Optional[torch.optim.Optimizer],
    total_steps: int,
    update: int,
    args: argparse.Namespace,
    metrics: Optional[Dict] = None,
    total_actual_steps: Optional[int] = None,
) -> None:
    torch.save(
        {
            "policy": policy.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "total_primitive_steps": total_steps,
            "total_actual_steps": (
                total_steps if total_actual_steps is None else total_actual_steps
            ),
            "update": update,
            "args": vars(args),
            "metrics": metrics or {},
            "model": "ppo",
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO on partially observable Boxoban (default: PPO + Map)")
    parser.add_argument(
        "--levels-dir",
        default=str(TRAIN_LEVELS),
    )
    parser.add_argument("--max-level-files", type=int, default=10)
    parser.add_argument("--max-levels", type=int, default=10_000)
    parser.add_argument(
        "--eval-levels-dir",
        default=str(VALID_LEVELS),
    )
    parser.add_argument("--eval-max-level-files", type=int, default=1)
    parser.add_argument("--eval-max-levels", type=int, default=256)
    parser.add_argument("--eval-offset", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--require-boxes", type=int, default=4)

    parser.add_argument("--total-primitive-steps", type=int, default=5_000_000)
    parser.add_argument("--rollout-steps", type=int, default=12_000)
    parser.add_argument("--chunk-length", type=int, default=None, help="default: 64 for step, 16 for macro")
    parser.add_argument("--minibatch-steps", type=int, default=None, help="default: 2048 for step, 512 for macro")
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--run-label", default="ppo", help="run folder name: <time>_<run label>_seed<seed>")
    parser.add_argument(
        "--observation", choices=["map", "view", "full", "belief", "current"], default="map",
        help="map: accumulated map. view: latest 7x7 view only. "
        f"full: the environment view becomes {FULL_VIEW_SIZE}x{FULL_VIEW_SIZE}, so the first "
        "observation reveals the whole 10x10 board.  (belief / current: stored names of map / view)",
    )
    parser.add_argument(
        "--action-scope", choices=["step", "macro", "one-step"], default="step",
        help="step: every decision is one primitive step. macro: move to a cell / push. (one-step: stored name of step)",
    )
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--gae-decay", choices=["per-step", "per-decision"], default="per-step",
                        help="per-step: lambda^d for a decision of d primitive steps. per-decision: lambda once.")
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument("--entropy-start", type=float, default=0.025)
    parser.add_argument("--entropy-end", type=float, default=0.005)
    parser.add_argument(
        "--entropy-anneal-steps", type=int, default=None,
        help="Steps over which entropy decays to --entropy-end, then stays there. "
        "Default: --total-primitive-steps. When extending a finished run with "
        "--checkpoint, pass the original budget so the coefficient does not jump back up.",
    )
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--target-kl", type=float, default=0.03)

    parser.add_argument("--view-size", type=int, default=7)  # 5 -> 7
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--max-goto-steps", type=int, default=10)
    parser.add_argument("--one-step-macro", action="store_true",
                        help="with --action-scope macro: every move/push decision lasts one BFS step")
    parser.add_argument("--max-macros", type=int, default=120)
    parser.add_argument("--macro-cost", type=float, default=-0.003, help="cost of every decision")
    parser.add_argument("--goto-no-path-penalty", type=float, default=-0.01)
    parser.add_argument("--goto-blocked-penalty", type=float, default=0.0)
    parser.add_argument("--goto-timeout-penalty", type=float, default=0.0)
    parser.add_argument("--push-blocked-penalty", type=float, default=-0.02)
    parser.add_argument("--push-timeout-penalty", type=float, default=-0.05)
    parser.add_argument("--solve-bonus", type=float, default=3.0)

    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--n-res-blocks", type=int, default=4)
    parser.add_argument("--eval-interval", type=int, default=100_000)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    parser.add_argument("--checkpoint", default=None, help="continue training from this checkpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output-root", default=str(REPO / "runs"))
    args = parser.parse_args()
    # CLI names -> the names stored in config.json
    args.observation = {"map": "belief", "view": "current"}.get(args.observation, args.observation)
    args.action_scope = {"step": "one-step"}.get(args.action_scope, args.action_scope)
    if args.one_step_macro:
        if args.action_scope != "macro":
            parser.error("--one-step-macro needs --action-scope macro.")
        args.max_goto_steps = 1
    step = args.action_scope == "one-step" or args.one_step_macro
    if args.chunk_length is None:
        args.chunk_length = 64 if step else 16
    if args.minibatch_steps is None:
        args.minibatch_steps = 2048 if step else 512
    if args.total_primitive_steps < 1 or args.rollout_steps < 1:
        parser.error("Training and rollout step counts must be positive.")
    if args.observation == "current" and args.action_scope == "macro":
        parser.error("--observation view requires --action-scope step (macros plan on the accumulated map).")
    if args.observation == "full":
        if args.view_size not in (7, FULL_VIEW_SIZE):
            parser.error(f"--observation full sets --view-size {FULL_VIEW_SIZE}; do not pass another view size.")
        args.view_size = FULL_VIEW_SIZE
    if args.num_envs < 1:
        parser.error("--num-envs must be positive.")
    if args.chunk_length < 1:
        parser.error("--chunk-length must be positive.")
    if args.minibatch_steps < args.chunk_length:
        parser.error("--minibatch-steps must be at least --chunk-length.")
    if args.minibatch_steps % args.chunk_length != 0:
        parser.error("--minibatch-steps must be divisible by --chunk-length.")
    if args.eval_offset < 0 or args.eval_episodes < 1:
        parser.error("Evaluation offset/episodes are invalid.")
    if args.eval_offset + args.eval_episodes > args.eval_max_levels:
        parser.error("Evaluation slice exceeds --eval-max-levels.")
    return args


# ----------------------------------------------------------------------------- training
TRAINING_FIELDS = [
    "update", "step", "episodes", "successes", "success_rate",
    "reward_mean", "primitive_steps_mean", "actual_steps", "charged_steps",
    "total_actual_steps",
    "macro_steps_mean", "boxes_on_target_max_mean", "goto_mean",
    "push_mean", "entropy_coef", "loss", "policy_loss", "value_loss",
    "entropy", "approx_kl", "clip_fraction", "grad_norm",
    "minibatch_updates",
    "rollout_seconds", "ppo_seconds", "run_elapsed_seconds",
]
VALIDATION_FIELDS = [
    "update", "step", "total_actual_steps", "episodes", "solved", "success_rate",
    "reward_mean", "primitive_steps_mean", "macro_steps_mean",
    "boxes_on_target_max_mean",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def macro_config_from(args: argparse.Namespace) -> MacroConfig:
    return MacroConfig(
        max_goto_steps=args.max_goto_steps,
        max_macros=args.max_macros,
        macro_cost=args.macro_cost,
        goto_no_path_penalty=args.goto_no_path_penalty,
        goto_blocked_penalty=args.goto_blocked_penalty,
        goto_timeout_penalty=args.goto_timeout_penalty,
        push_blocked_penalty=args.push_blocked_penalty,
        push_timeout_penalty=args.push_timeout_penalty,
        action_scope=args.action_scope,
        observation=args.observation,
        one_step_push=args.one_step_macro,
    )


def resume_from_checkpoint(args, policy, optimizer, device):
    """Load weights and optimizer state; returns (total_steps, total_actual_steps, update)."""
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    saved_args = checkpoint.get("args", {})
    for key in ("observation", "action_scope", "hidden", "n_res_blocks"):
        if key in saved_args and saved_args[key] != getattr(args, key):
            raise ValueError(f"Checkpoint {key}={saved_args[key]!r}, requested {getattr(args, key)!r}.")
    policy.load_state_dict(checkpoint["policy"], strict=True)
    if checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    total_steps = int(checkpoint.get("total_primitive_steps", 0))
    return total_steps, int(checkpoint.get("total_actual_steps", total_steps)), int(checkpoint.get("update", 0))


def create_run_dir(args, policy, macro_config, n_train_levels: int, n_eval_levels: int) -> Path:
    """runs/<time>_<run label>_seed<seed>/ with checkpoints/ and config.json (every option of the run)."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / f"{timestamp}_{args.run_label}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    config = {
        **vars(args),
        "model": "ppo",
        "parameters": parameter_count(policy),
        "train_levels_loaded": n_train_levels,
        "eval_levels_loaded": n_eval_levels,
        "macro_config": asdict(macro_config),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_dir


def entropy_coefficient(args, total_steps: int) -> float:
    """Linear decay from --entropy-start to --entropy-end over the anneal steps."""
    anneal_steps = args.entropy_anneal_steps or args.total_primitive_steps
    progress = min(1.0, total_steps / max(1, anneal_steps))
    return args.entropy_start + progress * (args.entropy_end - args.entropy_start)


def main() -> None:
    args = parse_args()
    run_started_at = time.perf_counter()
    torch.set_num_threads(args.torch_threads)
    seed_everything(args.seed)
    device = torch.device(args.device)

    # this order fixes the random draws (runs are reproducible)
    train_levels = load_boxoban_levels(args.levels_dir, args.max_level_files, args.max_levels,
                                       require_boxes=args.require_boxes)
    eval_levels = load_boxoban_levels(args.eval_levels_dir, args.eval_max_level_files, args.eval_max_levels,
                                      require_boxes=args.require_boxes)
    envs = [
        BoxobanEnv(train_levels, view_size=args.view_size, max_steps=args.max_steps,
                   seed=args.seed + env_idx, solve_bonus=args.solve_bonus)
        for env_idx in range(args.num_envs)
    ]
    macro_config = macro_config_from(args)
    policy = MapPolicy(hidden=args.hidden, n_res_blocks=args.n_res_blocks).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    total_steps, total_actual_steps, update = 0, 0, 0
    if args.checkpoint:
        total_steps, total_actual_steps, update = resume_from_checkpoint(args, policy, optimizer, device)

    run_dir = create_run_dir(args, policy, macro_config, len(train_levels), len(eval_levels))
    checkpoint_dir = run_dir / "checkpoints"
    print(f"Device: {device}")
    print(f"Run directory: {run_dir}")
    print(f"Parameters: {parameter_count(policy):,}")
    print(f"Train/eval levels: {len(train_levels):,}/{len(eval_levels):,}")
    print("Model: "
          + {"belief": "map", "current": "7x7 view", "full": f"full board (view {args.view_size})"}[args.observation]
          + " + " + ("move/push macro" if args.action_scope == "macro" else "one-step actions")
          + f" + PPO (gamma {args.gamma}, lambda {args.gae_lambda})")
    print(f"chunk length {args.chunk_length}, minibatch steps {args.minibatch_steps}")

    def checkpoint(name: str, metrics: Optional[Dict] = None) -> None:
        save_checkpoint(checkpoint_dir / name, policy, optimizer, total_steps, update, args, metrics,
                        total_actual_steps)

    next_eval_step = (
        (total_steps // args.eval_interval + 1) * args.eval_interval
        if args.eval_interval > 0 else math.inf
    )
    while total_steps < args.total_primitive_steps:
        # 1. collect a rollout with the current policy
        rollout_started_at = time.perf_counter()
        episodes = collect_episodes(
            envs, policy, device, macro_config, args.gamma, args.gae_lambda, args.gae_decay == "per-decision",
            rollout_steps=min(args.rollout_steps, args.total_primitive_steps - total_steps),
        )
        rollout_seconds = time.perf_counter() - rollout_started_at
        rollout_charged = sum(max(1, episode.charged_steps) for episode in episodes)
        rollout_actual = sum(episode.primitive_steps for episode in episodes)
        total_steps += rollout_charged
        total_actual_steps += rollout_actual
        update += 1

        # 2. PPO update, then BatchNorm statistics
        entropy_coef = entropy_coefficient(args, total_steps)
        ppo_started_at = time.perf_counter()
        metrics = ppo_update(
            policy, optimizer, episodes, device, args.chunk_length, args.minibatch_steps, args.ppo_epochs,
            args.clip_coef, args.value_coef, entropy_coef, args.max_grad_norm, args.target_kl,
        )
        refresh_batchnorm_stats(policy, episodes, device)
        ppo_seconds = time.perf_counter() - ppo_started_at

        # 3. log and checkpoint
        successes = sum(episode.solved for episode in episodes)
        train_row = {
            "update": update,
            "step": total_steps,
            "episodes": len(episodes),
            "successes": successes,
            "success_rate": successes / len(episodes),
            "reward_mean": float(np.mean([e.reward for e in episodes])),
            "primitive_steps_mean": float(np.mean([e.primitive_steps for e in episodes])),
            "actual_steps": rollout_actual,
            "charged_steps": rollout_charged,
            "total_actual_steps": total_actual_steps,
            "macro_steps_mean": float(np.mean([e.macro_steps for e in episodes])),
            "boxes_on_target_max_mean": float(np.mean([e.boxes_on_target_max for e in episodes])),
            "goto_mean": float(np.mean([e.goto_count for e in episodes])),
            "push_mean": float(np.mean([e.push_count for e in episodes])),
            "entropy_coef": entropy_coef,
            **metrics,
            "rollout_seconds": rollout_seconds,
            "ppo_seconds": ppo_seconds,
            "run_elapsed_seconds": time.perf_counter() - run_started_at,
        }
        append_csv(run_dir / "training_log.csv", train_row, TRAINING_FIELDS)
        print(
            f"step={total_steps:>10,} update={update:>3} "
            f"success={successes}/{len(episodes)} ({train_row['success_rate']:.2f}) "
            f"boxes_max={train_row['boxes_on_target_max_mean']:.2f} "
            f"reward={train_row['reward_mean']:.3f} "
            f"primitive_len={train_row['primitive_steps_mean']:.1f} "
            f"actual/charged={rollout_actual:,}/{rollout_charged:,} "
            f"macro_len={train_row['macro_steps_mean']:.1f} "
            f"kl={metrics['approx_kl']:.4f} "
            f"v_loss={metrics['value_loss']:.4f}",
            flush=True,
        )
        if update % args.checkpoint_interval == 0:
            checkpoint("latest.pt", metrics=train_row)  # to resume an interrupted run

        # 4. validation (greedy, valid levels 0-31)
        if total_steps >= next_eval_step or total_steps >= args.total_primitive_steps:
            evaluation = evaluate_policy(
                eval_levels, policy, device, macro_config, args.view_size, args.max_steps, args.solve_bonus,
                args.seed + 10_000, args.eval_offset, args.eval_episodes, args.num_envs,
            )
            validation_row = {"update": update, "step": total_steps, "total_actual_steps": total_actual_steps,
                              **evaluation}
            append_csv(run_dir / "validation_log.csv", validation_row, VALIDATION_FIELDS)
            print(
                f"validation step={total_steps:,} "
                f"success={evaluation['solved']}/{evaluation['episodes']} ({evaluation['success_rate']:.3f}) "
                f"boxes_max={evaluation['boxes_on_target_max_mean']:.2f}",
                flush=True,
            )
            if args.eval_interval > 0:
                while next_eval_step <= total_steps:
                    next_eval_step += args.eval_interval

    checkpoint("final.pt")


# ----------------------------------------------------------------------------- loading a run
def load_policy(config: Dict, checkpoint_path: Path, device: torch.device) -> MapPolicy:
    """The policy of a run (its config.json) with the weights of one of its checkpoints."""
    if config.get("model") != "ppo":
        raise SystemExit(f"{config.get('model')}: not a run of src/ppo.py")
    policy = MapPolicy(hidden=config["hidden"], n_res_blocks=config["n_res_blocks"]).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    policy.load_state_dict(checkpoint["policy"], strict=True)
    return policy


if __name__ == "__main__":
    main()
