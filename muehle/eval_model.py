"""Measure a trained model against fixed opponents.

    python -m muehle.eval_model                       # checkpoint.pt vs random, easy, medium
    python -m muehle.eval_model checkpoint_v2.pt --vs random easy medium hard runs/v1.pt

An opponent is random, easy, medium, hard, or the path of another checkpoint (.pt).
The model plays greedily, half the games as White and half as Black.
"""

from __future__ import annotations

import argparse
import time

from .dqn_player import DQNPlayer
from .game import BLACK, WHITE, new_game
from .players import MinimaxPlayer, RandomPlayer


def make_opponent(name: str, seed: int = 0):
    if name.endswith(".pt"):
        return DQNPlayer(name, epsilon=0.1, seed=seed)    # a little randomness, else every game is identical
    if name == "random":
        return RandomPlayer(seed=seed)
    return MinimaxPlayer.level(name, seed=seed)


def play_match(model, opponent, games: int = 100, **rules) -> dict:
    """Returns win/draw/loss counts from the point of view of `model`."""
    stats = {"win": 0, "draw": 0, "loss": 0}
    for g in range(games):
        me = WHITE if g % 2 == 0 else BLACK
        s = new_game(**rules)
        while not s.is_over():
            s = s.apply((model if s.to_move == me else opponent).choose(s))
        r = s.result()
        stats["draw" if r == 0 else "win" if r == me else "loss"] += 1
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="checkpoint.pt")
    ap.add_argument("--vs", nargs="+", default=["random", "easy", "medium"], metavar="OPPONENT")
    ap.add_argument("--games", type=int, default=100)
    args = ap.parse_args(argv)

    model = DQNPlayer(args.model)
    print(f"{model.name}, {args.games} games per opponent\n")
    print(f"{'opponent':16s} {'win':>5s} {'draw':>5s} {'loss':>5s}")
    for name in args.vs:
        t = time.time()
        st = play_match(model, make_opponent(name), args.games, flying=True, draw_plies=100)
        pct = {k: 100 * v / args.games for k, v in st.items()}
        print(f"{name:16s} {pct['win']:4.0f}% {pct['draw']:4.0f}% {pct['loss']:4.0f}%   ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
