"""Train a DQN agent for Mühle against a fixed opponent.  Run: python -m muehle.train"""
import copy
import csv
import random
from dataclasses import dataclass, asdict

import torch

from muehle.dqn import dqn_update, sync_target
from muehle.players import MinimaxPlayer, RandomPlayer
from muehle.policy import epsilon_at, select_action
from muehle.qnet import QNetwork
from muehle.replay import ReplayBuffer
from muehle.vs_env import VsOpponentEnv


@dataclass
class Config:
    total_steps: int = 200_000      # agent steps (about 2,500 games)
    buffer_size: int = 50_000
    batch_size: int = 64
    lr: float = 1e-4
    gamma: float = 0.95
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 100_000
    warmup: int = 2_000             # transitions in the buffer before the first update
    target_sync: int = 10_000        # steps between w- <- w
    capture_reward: float = 0.1
    eval_every: int = 10_000
    eval_games: int = 100
    seed: int = 0


def evaluate(net, opponent, games: int, seed: int) -> dict:
    """Greedy play (epsilon = 0), half the games as White, half as Black."""
    rng = random.Random(seed)
    stats = {"win": 0, "draw": 0, "loss": 0}
    for g in range(games):
        color = 1 if g % 2 == 0 else 2                       # 1 = WHITE, 2 = BLACK
        env = VsOpponentEnv(opponent, agent_color=color, seed=seed + g)
        obs, mask = env.reset()
        done = False
        while not done:
            obs, _, done, mask = env.step(select_action(net, obs, mask, 0.0, rng))
        stats[{1: "win", 0: "draw", -1: "loss"}[env.outcome()]] += 1
    return {k: v / games for k, v in stats.items()}

def train(cfg: Config) -> None:
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    # TODO 1-4: environment, networks, optimizer, buffer
    env = VsOpponentEnv(RandomPlayer(seed=cfg.seed), agent_color=None, seed=cfg.seed,
                        capture_reward=cfg.capture_reward, flying=True)
    net = QNetwork()
    target_net = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(cfg.buffer_size, seed=cfg.seed)

    log = open("train_log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "games", "epsilon", "loss", "win_random", "draw_random", "loss_random"])

    obs, mask = env.reset()
    games, losses = 0, []
    for step in range(1, cfg.total_steps + 1):
        # TODO 5: epsilon-greedy action
        eps = epsilon_at(step, cfg.eps_start, cfg.eps_end, cfg.eps_decay_steps)
        action = select_action(net, obs, mask, eps, rng)

        # TODO 6: act, store (s, a, r, s', d, mask of s'), move on
        next_obs, reward, done, next_mask = env.step(action)
        buffer.add(obs, action, reward, next_obs, done, next_mask)
        obs, mask = next_obs, next_mask

        # TODO 7: learn from a random mini-batch once the buffer is warm
        if len(buffer) >= cfg.warmup:
            batch = buffer.sample(cfg.batch_size)
            losses.append(dqn_update(net, target_net, optimizer, batch, cfg.gamma))

        # TODO 8: w- <- w at fixed intervals
        if step % cfg.target_sync == 0:
            sync_target(net, target_net)

        # TODO 9: game over -> next game
        if done:
            games += 1
            obs, mask = env.reset()

        if step % cfg.eval_every == 0:
            if step % cfg.eval_every == 0:
                res = evaluate(net, RandomPlayer(seed=step), cfg.eval_games, seed=10_000 + step)
            avg_loss = sum(losses) / len(losses) if losses else float("nan")
            losses = []
            print(f"step {step:>7}  games {games:>5}  eps {eps:.2f}  loss {avg_loss:.4f}  "
                  f"vs random: win {res['win']:.0%} draw {res['draw']:.0%} loss {res['loss']:.0%}")
            writer.writerow([step, games, eps, avg_loss, res["win"], res["draw"], res["loss"]])
            log.flush()
            torch.save({"model": net.state_dict(), "config": asdict(cfg), "step": step},
                       "checkpoint.pt")
    log.close()


if __name__ == "__main__":
    train(Config())