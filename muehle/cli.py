"""Play Mühle in the terminal: ``python -m muehle.cli --level medium``.

Against your trained model: ``python -m muehle.cli --model checkpoint.pt``.

Enter a point to place (``d6``), two points to move (``d6 d5`` or ``d6-d5``),
and a point to remove after closing a mill. ``undo`` takes back your last
turn, ``quit`` exits.
"""

from __future__ import annotations

import argparse
import re

from .board import LABEL_TO_INDEX
from .game import BLACK, WHITE, decode_action, move_action, new_game, place_action, remove_action, action_to_str
from .players import MinimaxPlayer, RandomPlayer
from .render import render

NAMES = {WHITE: "White (W)", BLACK: "Black (B)"}


def parse(text: str, state) -> int | None:
    pts = [LABEL_TO_INDEX.get(p) for p in re.split(r"[\s\-x,]+", text.strip().lower()) if p]
    if not pts or None in pts:
        return None
    if state.pending_removal and len(pts) == 1:
        return remove_action(pts[0])
    if state.phase() == "place" and len(pts) == 1:
        return place_action(pts[0])
    if len(pts) == 2:
        return move_action(*pts)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", choices=["random", *MinimaxPlayer.LEVELS], default="medium")
    ap.add_argument("--black", action="store_true", help="play Black (the computer starts)")
    ap.add_argument("--no-flying", action="store_true", help="no flying with three pieces")
    ap.add_argument("--model", metavar="CHECKPOINT", help="play against a trained DQN, e.g. checkpoint.pt")
    ap.add_argument("--epsilon", type=float, default=0.0,
                    help="with --model: chance of a random move (makes it weaker, default 0)")
    args = ap.parse_args(argv)

    if args.model:
        from .dqn_player import DQNPlayer   # needs torch, so only imported when used
        ai = DQNPlayer(args.model, epsilon=args.epsilon)
    else:
        ai = RandomPlayer() if args.level == "random" else MinimaxPlayer.level(args.level)
    print(f"Opponent: {ai.name}")
    human = BLACK if args.black else WHITE
    s = new_game(flying=not args.no_flying)
    history = [s]
    last = None
    while s.result() is None:
        print("\n" + render(s, {decode_action(last)[2]} if last is not None else None))
        print(f"In hand: W {s.hand(WHITE)}  B {s.hand(BLACK)}   On board: W {s.on_board(WHITE)}  B {s.on_board(BLACK)}")
        if s.to_move != human:
            last = ai.choose(s)
            print(f"Computer plays {action_to_str(last)}")
            s = s.apply(last)
            history.append(s)
            continue
        prompt = {"place": "place on", "move": "move from to", "fly": "fly from to"}[s.phase()]
        if s.pending_removal:
            prompt = "Mill! remove which piece"
        text = input(f"{NAMES[human]}, {prompt}: ").strip().lower()
        if text in ("q", "quit", "exit"):
            return
        if text == "undo":
            # Go back to the last position where it was the human's normal turn.
            while len(history) > 1:
                history.pop()
                if history[-1].to_move == human and not history[-1].pending_removal:
                    break
            s, last = history[-1], None
            continue
        a = parse(text, s)
        if a is None or a not in s.legal_actions():
            print("Not a legal move. Legal:", ", ".join(action_to_str(x) for x in s.legal_actions()))
            continue
        s, last = s.apply(a), a
        history.append(s)
    print("\n" + render(s))
    r = s.result()
    print("Draw." if r == 0 else ("You win!" if r == human else "The computer wins."))


if __name__ == "__main__":
    main()
