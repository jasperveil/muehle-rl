"""Rules of Mühle as an immutable game state.

A turn that closes a mill is split into two steps: the move itself, then a
separate *remove* step taken by the same player. This keeps the action space
small and flat, which suits a neural network:

* ``0 .. 23``     place a piece on point ``a``
* ``24 .. 599``   move from ``(a - 24) // 24`` to ``(a - 24) % 24``
* ``600 .. 623``  remove the opponent's piece on point ``a - 600``

Rules implemented (standard tournament rules unless noted):

* 9 pieces each, White starts. All pieces are placed before any are moved.
* Closing a mill removes one opponent piece. Pieces in a mill are protected
  unless every opponent piece is in a mill. Closing two mills at once still
  removes only one piece.
* With exactly 3 pieces left a player may "fly" to any empty point
  (``flying=False`` turns this off, a common house rule).
* A player loses with fewer than 3 pieces or with no legal move.
* Draw (house rule for training): ``draw_plies`` plies in a row without a
  removal. Many families play on instead; adjust as needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .board import ADJACENT, LABELS, MILLS_BY_POINT, N_POINTS

EMPTY, WHITE, BLACK = 0, 1, 2
PIECES_PER_PLAYER = 9

N_PLACE = N_POINTS
MOVE_OFFSET = N_PLACE
REMOVE_OFFSET = MOVE_OFFSET + N_POINTS * N_POINTS
N_ACTIONS = REMOVE_OFFSET + N_POINTS  # 624


def opponent(player: int) -> int:
    return BLACK if player == WHITE else WHITE


def place_action(to: int) -> int:
    return to


def move_action(frm: int, to: int) -> int:
    return MOVE_OFFSET + frm * N_POINTS + to


def remove_action(point: int) -> int:
    return REMOVE_OFFSET + point


def decode_action(a: int) -> tuple[str, int | None, int]:
    """Return ``(kind, from, to)``; kind is ``place``, ``move`` or ``remove``."""
    if not 0 <= a < N_ACTIONS:
        raise ValueError(f"action out of range: {a}")
    if a < MOVE_OFFSET:
        return "place", None, a
    if a < REMOVE_OFFSET:
        frm, to = divmod(a - MOVE_OFFSET, N_POINTS)
        return "move", frm, to
    return "remove", None, a - REMOVE_OFFSET


def action_to_str(a: int) -> str:
    kind, frm, to = decode_action(a)
    if kind == "place":
        return LABELS[to]
    if kind == "move":
        return f"{LABELS[frm]}-{LABELS[to]}"
    return f"x{LABELS[to]}"


@dataclass(frozen=True)
class Rules:
    flying: bool = True
    draw_plies: int = 100


@dataclass(frozen=True)
class State:
    board: tuple[int, ...] = (EMPTY,) * N_POINTS
    to_move: int = WHITE
    in_hand: tuple[int, int] = (PIECES_PER_PLAYER, PIECES_PER_PLAYER)  # (white, black)
    pending_removal: bool = False
    plies_since_removal: int = 0
    ply: int = 0
    rules: Rules = field(default_factory=Rules)

    # ----- counting -------------------------------------------------------
    def hand(self, player: int) -> int:
        return self.in_hand[player - 1]

    def on_board(self, player: int) -> int:
        return self.board.count(player)

    def total(self, player: int) -> int:
        return self.hand(player) + self.on_board(player)

    def phase(self, player: int | None = None) -> str:
        """``place``, ``move`` or ``fly`` for ``player`` (default: side to move)."""
        p = self.to_move if player is None else player
        if self.hand(p) > 0:
            return "place"
        if self.rules.flying and self.on_board(p) == 3:
            return "fly"
        return "move"

    def in_mill(self, point: int) -> bool:
        p = self.board[point]
        return p != EMPTY and any(all(self.board[q] == p for q in m) for m in MILLS_BY_POINT[point])

    # ----- moves ----------------------------------------------------------
    def removable(self) -> list[int]:
        opp = opponent(self.to_move)
        theirs = [i for i in range(N_POINTS) if self.board[i] == opp]
        free = [i for i in theirs if not self.in_mill(i)]
        return free or theirs

    def legal_actions(self) -> list[int]:
        if self.result() is not None:
            return []
        return self._candidate_actions()

    def _candidate_actions(self) -> list[int]:
        if self.pending_removal:
            return [remove_action(i) for i in self.removable()]
        b, me = self.board, self.to_move
        empties = [i for i in range(N_POINTS) if b[i] == EMPTY]
        phase = self.phase()
        if phase == "place":
            return [place_action(i) for i in empties]
        mine = [i for i in range(N_POINTS) if b[i] == me]
        if phase == "fly":
            return [move_action(f, t) for f in mine for t in empties]
        return [move_action(f, t) for f in mine for t in ADJACENT[f] if b[t] == EMPTY]

    def apply(self, a: int) -> "State":
        kind, frm, to = decode_action(a)
        if a not in self.legal_actions():
            raise ValueError(f"illegal action {action_to_str(a)} ({a})")
        board = list(self.board)
        me = self.to_move
        hand = list(self.in_hand)
        if kind == "remove":
            board[to] = EMPTY
            return replace(self, board=tuple(board), to_move=opponent(me), pending_removal=False,
                           plies_since_removal=0, ply=self.ply + 1)
        if kind == "place":
            hand[me - 1] -= 1
        else:
            board[frm] = EMPTY
        board[to] = me
        mill = any(all(board[q] == me for q in m) for m in MILLS_BY_POINT[to])
        has_target = opponent(me) in board
        if mill and has_target:
            return replace(self, board=tuple(board), in_hand=tuple(hand), pending_removal=True,
                           ply=self.ply + 1)
        return replace(self, board=tuple(board), in_hand=tuple(hand), to_move=opponent(me),
                       plies_since_removal=self.plies_since_removal + 1, ply=self.ply + 1)

    # ----- outcome --------------------------------------------------------
    def result(self) -> int | None:
        """``None`` while playing, ``0`` for a draw, else the winner."""
        if self.pending_removal:
            return None
        for p in (WHITE, BLACK):
            if self.total(p) < 3:
                return opponent(p)
        if not self._candidate_actions():
            return opponent(self.to_move)
        if self.plies_since_removal >= self.rules.draw_plies:
            return 0
        return None

    def is_over(self) -> bool:
        return self.result() is not None


def new_game(flying: bool = True, draw_plies: int = 100) -> State:
    return State(rules=Rules(flying=flying, draw_plies=draw_plies))
