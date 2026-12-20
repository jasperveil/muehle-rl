"""Computer opponents: random and alpha-beta minimax with difficulty levels."""

from __future__ import annotations

import random

from .board import ADJACENT, MILLS, N_POINTS
from .game import BLACK, EMPTY, WHITE, State, opponent

WIN = 100_000


def evaluate(s: State) -> float:
    """Heuristic score from White's point of view."""
    r = s.result()
    if r is not None:
        return 0 if r == 0 else (WIN if r == WHITE else -WIN)
    score = 0.0
    for p, sign in ((WHITE, 1), (BLACK, -1)):
        score += sign * 100 * s.total(p)
        for m in MILLS:
            vals = [s.board[q] for q in m]
            mine, empty = vals.count(p), vals.count(EMPTY)
            if mine == 3:
                score += sign * 8
            elif mine == 2 and empty == 1:
                score += sign * 4
        if s.hand(p) == 0 and s.phase(p) == "move":
            score += sign * 2 * _mobility(s, p)
    if s.pending_removal:
        score += 100 if s.to_move == WHITE else -100
    return score


def _mobility(s: State, p: int) -> int:
    return sum(1 for i in range(N_POINTS) if s.board[i] == p for t in ADJACENT[i] if s.board[t] == EMPTY)


class RandomPlayer:
    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def choose(self, s: State) -> int:
        return self.rng.choice(s.legal_actions())


class MinimaxPlayer:
    """Alpha-beta search. ``depth`` counts plies; a removal is its own ply.

    ``blunder`` is the chance of playing a random legal move instead, which
    makes the easy levels feel human rather than just shallow.
    """

    LEVELS = {"easy": (1, 0.35), "medium": (2, 0.1), "hard": (4, 0.0)}

    def __init__(self, depth: int = 3, blunder: float = 0.0, seed: int | None = None):
        self.depth, self.blunder = depth, blunder
        self.rng = random.Random(seed)
        self.name = f"minimax-d{depth}"

    @classmethod
    def level(cls, name: str, seed: int | None = None) -> "MinimaxPlayer":
        depth, blunder = cls.LEVELS[name]
        p = cls(depth, blunder, seed)
        p.name = f"minimax-{name}"
        return p

    def choose(self, s: State) -> int:
        actions = s.legal_actions()
        if self.rng.random() < self.blunder:
            return self.rng.choice(actions)
        self.rng.shuffle(actions)
        maximize = s.to_move == WHITE
        best, best_val = actions[0], None
        alpha, beta = -float("inf"), float("inf")
        for a in actions:
            v = self._search(s.apply(a), self.depth - 1, alpha, beta)
            if best_val is None or (v > best_val if maximize else v < best_val):
                best, best_val = a, v
            if maximize:
                alpha = max(alpha, v)
            else:
                beta = min(beta, v)
        return best

    def _search(self, s: State, depth: int, alpha: float, beta: float) -> float:
        r = s.result()
        if r is not None:
            # Prefer quicker wins and slower losses.
            return 0 if r == 0 else (WIN + depth if r == WHITE else -WIN - depth)
        if depth <= 0:
            return evaluate(s)
        maximize = s.to_move == WHITE
        val = -float("inf") if maximize else float("inf")
        for a in s.legal_actions():
            v = self._search(s.apply(a), depth - 1, alpha, beta)
            if maximize:
                val = max(val, v)
                alpha = max(alpha, v)
            else:
                val = min(val, v)
                beta = min(beta, v)
            if alpha >= beta:
                break
        return val
