"""Train v2: start from your v1 weights and play against a mix of opponents.

    python -m muehle.train_v2

Before the first run, copy your v1 model:  cp checkpoint.pt runs/v1.pt
(the script does this for you if runs/v1.pt is missing).

Every game a new opponent is drawn from the pool (random, your v1, minimax easy,
minimax medium). A fixed mix is still one stationary MDP, so DQN applies as before.
Writes train_log_v2.csv, checkpoint_v2.pt (latest) and best_v2.pt (best so far
against easy + medium). Plot with:  python plot_training.py train_log_v2.csv --live
"""

from __future__ import annotations

import copy
import csv
import os
import random
import shutil
import time
from dataclasses import dataclass, field

import torch

from .dqn import dqn_update, sync_target
from .dqn_player import DQNPlayer
from .eval_model import play_match
from .players import MinimaxPlayer, RandomPlayer
from .policy import epsilon_at, select_action
from .qnet import QNetwork
from .replay import ReplayBuffer
from .vs_env import VsOpponentEnv


@dataclass
class Config:
    v1_path: str = "runs/v1.pt"
    total_steps: int = 300_000
    buffer_size: int = 100_000
    batch_size: int = 64
    lr: float = 1e-4
    gamma: float = 0.95              # what kept your v1 run stable
    eps_start: float = 0.3           # v1 already knows the rules: no need to start fully random
    eps_end: float = 0.05
    eps_decay_steps: int = 100_000
    warmup: int = 5_000
    target_sync: int = 10_000
    capture_reward: float = 0.1
    # who v2 plays against while training, and how often
    opponents: dict = field(default_factory=lambda: {"random": 0.2, "v1": 0.3, "easy": 0.25, "medium": 0.25})
    eval_every: int = 10_000
    eval_games: int = 50             # per opponent
    seed: int = 0


class OpponentPool:
    """Behaves like one player; call new_game() before each game to draw the next opponent."""

    def __init__(self, players: dict, weights: dict, seed: int):
        self.players, self.names = players, list(weights)
        self.weights = [weights[n] for n in self.names]
        self.rng = random.Random(seed)
        self.current = self.names[0]

    def new_game(self) -> str:
        self.current = self.rng.choices(self.names, self.weights)[0]
        return self.current

    def choose(self, state) -> int:
        return self.players[self.current].choose(state)


class GreedyNet:
    """The network being trained, as a player for evaluation (epsilon = 0)."""

    def __init__(self, net):
        self.net, self.rng = net, random.Random(0)

    def choose(self, state) -> int:
        from .env import action_mask, encode
        return select_action(self.net, encode(state), action_mask(state), 0.0, self.rng)


def train(cfg: Config) -> None:
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    if not os.path.exists(cfg.v1_path):
        if not os.path.exists("checkpoint.pt"):
            raise SystemExit(f"{cfg.v1_path} not found and no checkpoint.pt to copy from")
        os.makedirs(os.path.dirname(cfg.v1_path) or ".", exist_ok=True)
        shutil.copy("checkpoint.pt", cfg.v1_path)
        print(f"copied checkpoint.pt -> {cfg.v1_path}")

    v1 = DQNPlayer(cfg.v1_path, epsilon=0.1, seed=cfg.seed + 1)   # some randomness, so v2 cannot memorise one line
    players = {"random": RandomPlayer(seed=cfg.seed + 2), "v1": v1,
               "easy": MinimaxPlayer.level("easy", seed=cfg.seed + 3),
               "medium": MinimaxPlayer.level("medium", seed=cfg.seed + 4)}
    pool = OpponentPool(players, cfg.opponents, cfg.seed)
    env = VsOpponentEnv(pool, agent_color=None, seed=cfg.seed, capture_reward=cfg.capture_reward,
                        flying=True, draw_plies=100)

    net = QNetwork()
    net.load_state_dict(v1.net.state_dict())          # start from v1, do not relearn the rules
    target_net = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_size, seed=cfg.seed)

    eval_names = ["random", "easy", "medium", "v1"]
    log = open("train_log_v2.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "games", "epsilon", "loss"]
                    + [f"{k}_{n}" for n in eval_names for k in ("win", "draw", "loss")])

    pool.new_game()
    obs, mask = env.reset()
    games, losses, best, t0 = 0, [], -1.0, time.time()
    for step in range(1, cfg.total_steps + 1):
        eps = epsilon_at(step, cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)
        action = select_action(net, obs, mask, eps, rng)
        next_obs, reward, done, next_mask = env.step(action)
        buffer.add(obs, action, reward, next_obs, done, next_mask)
        obs, mask = next_obs, next_mask

        if len(buffer) >= cfg.warmup:
            losses.append(dqn_update(net, target_net, optimizer, buffer.sample(cfg.batch_size), cfg.gamma))
        if step % cfg.target_sync == 0:
            sync_target(net, target_net)
        if done:
            games += 1
            pool.new_game()
            obs, mask = env.reset()

        if step % cfg.eval_every == 0:
            me = GreedyNet(net)
            res = {n: play_match(me, players[n], cfg.eval_games, flying=True, draw_plies=100) for n in eval_names}
            pct = {n: {k: v / cfg.eval_games for k, v in r.items()} for n, r in res.items()}
            mean_loss = sum(losses) / len(losses) if losses else float("nan")
            losses = []
            writer.writerow([step, games, f"{eps:.3f}", f"{mean_loss:.5f}"]
                            + [f"{pct[n][k]:.2f}" for n in eval_names for k in ("win", "draw", "loss")])
            log.flush()
            print(f"step {step:7d}  games {games:5d}  eps {eps:.2f}  loss {mean_loss:.4f} | "
                  + "  ".join(f"{n} {100 * pct[n]['win']:.0f}/{100 * pct[n]['draw']:.0f}/{100 * pct[n]['loss']:.0f}"
                              for n in eval_names) + f"  ({time.time() - t0:.0f}s)")
            ckpt = {"model": net.state_dict(), "step": step}
            torch.save(ckpt, "checkpoint_v2.pt")
            score = pct["easy"]["win"] + pct["medium"]["win"] + 0.5 * (pct["easy"]["draw"] + pct["medium"]["draw"])
            if score > best:                       # keep the best, in case training collapses later
                best = score
                torch.save(ckpt, "best_v2.pt")
                print(f"    new best_v2.pt (easy+medium score {score:.2f})")
    log.close()


if __name__ == "__main__":
    train(Config())
