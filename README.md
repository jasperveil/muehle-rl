# muehle-rl

Mühle (Nine Men's Morris) with computer opponents and a reinforcement-learning
environment. The goal is an AI that's fun to play against, including for
people who learned the game at a kitchen table rather than from a rulebook.

## What's here

| Path | What it is |
|---|---|
| `muehle/game.py` | Rules as an immutable `State`. Actions are integers 0–623 (place / move / remove). |
| `muehle/players.py` | `RandomPlayer` and `MinimaxPlayer` (alpha-beta; levels `easy`, `medium`, `hard`). |
| `muehle/env.py` | RL interface: `encode(state)` (81 floats, side-to-move view), `action_mask`, `MuehleEnv`. |
| `muehle/vs_env.py` | Single-agent env for DQN: a fixed opponent is part of the environment. Reward ±1 for win/loss plus ±`capture_reward` (default 0.1) per stone taken/lost. |
| `muehle/cli.py` | Play in the terminal. |
| `plot_training.py` | Plots `train_log.csv`: results vs the random player, TD loss and ε. `--live` redraws every 10 s during training. |
| `web/` | Playable browser board. `engine.js` is a port of the Python rules. |
| `tests/` | Rules tests, plus a check that `engine.js` agrees with Python move for move. |

## Play

Browser: open `web/index.html` (no server needed). Tap to place, tap a stone
and then its destination to move, tap a red-ringed stone to take it after a
mill. German or English, three strengths, undo.

Terminal:

```bash
python -m muehle.cli --level medium          # you are White
python -m muehle.cli --level hard --black    # computer starts
```

Type `d6` to place, `d6 d5` to move, `undo`, `quit`.

Against your trained model in the browser: `python -m muehle.export_model checkpoint.pt web/model.json`, open `web/index.html`, choose **My model** and load `model.json`. The browser runs the same network as PyTorch (checked by `tests/test_browser_model.py`).

Against your trained model in the terminal: `python -m muehle.cli --model checkpoint.pt` (add `--black` to let it start, `--epsilon 0.2` to make it weaker).

## Rules used

Standard rules: 9 stones each, White starts, all stones placed before moving,
a mill takes one stone (stones in mills are protected unless all are), jump
with 3 stones, lose with 2 stones or no move. Two choices are house rules and
easy to change:

- **Jumping** with 3 stones is on by default (`flying=False` / the checkbox turns it off).
- **Draw** after 100 plies with no stone taken (`draw_plies`). Real games often use threefold repetition instead.

If the family plays differently, change these before training: the AI learns
whatever rules the environment uses.

## Develop

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
```

The parity test needs Node; it is skipped without it.

## Next

Self-play training (PyTorch) against the minimax players as a benchmark, then
load the trained network into the browser board.
