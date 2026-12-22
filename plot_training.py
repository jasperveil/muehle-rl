"""Plot the training progress from train_log.csv (written by muehle.train).

    python plot_training.py            # draw once, save training.png
    python plot_training.py --live     # keep the window open and redraw every 10 s

Run it from the project folder, in a second terminal while training runs.
"""
import csv
import sys

import matplotlib.pyplot as plt

# categorical slots 1-3 of the validated default palette (light mode)
COLORS = {"win": "#257de0", "draw": "#00b894", "loss": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def read(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: [float(r[k]) for r in rows]
    return {k: col(k) for k in ("step", "epsilon", "loss", "win_random", "draw_random", "loss_random")}


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.tick_params(colors=MUTED, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def draw(fig, d):
    fig.clear()
    a1, a2, a3 = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 1]})
    x = [s / 1000 for s in d["step"]]
    ends = []
    for key, label in (("win", "Win"), ("draw", "Draw"), ("loss", "Loss")):
        y = [v * 100 for v in d[f"{key}_random"]]
        a1.plot(x, y, color=COLORS[key], linewidth=2, marker="o", markersize=4)
        ends.append([y[-1], f"{label} {y[-1]:.0f}%"])
    ends.sort()
    for i in range(1, len(ends)):                   # keep end labels at least 7 points apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 7)
    for y_label, text in ends:
        a1.annotate(text, (x[-1], y_label), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=10, annotation_clip=False)
    a1.set_ylim(0, 100)
    a1.axhline(50, color=MUTED, linewidth=1, linestyle=(0, (2, 3)))
    a1.set_title("Results against the random player (greedy, ε = 0)", loc="left", color=INK, fontsize=12)
    style(a1, "Games (%)")
    a2.plot(x, d["loss"], color=INK, linewidth=2)
    a2.set_title("Average TD loss (Huber) since last evaluation", loc="left", color=INK, fontsize=11)
    style(a2, "Loss")
    a3.plot(x, d["epsilon"], color=MUTED, linewidth=2)
    a3.set_ylim(0, 1.05)
    a3.set_title("Exploration ε", loc="left", color=INK, fontsize=11)
    style(a3, "ε")
    a3.set_xlabel("Agent steps (thousands)", color=MUTED)
    a1.set_xlim(0, max(x) * 1.12 if x else 1)      # room for the end labels
    fig.tight_layout()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else "train_log.csv"
    fig = plt.figure(figsize=(9, 8))
    if "--live" in sys.argv:                        # redraw every 10 s while training runs
        plt.ion()
        while plt.fignum_exists(fig.number):
            try:
                draw(fig, read(path))
            except (FileNotFoundError, ValueError, IndexError, KeyError):
                pass                                # file not written yet
            plt.pause(10)
    else:
        draw(fig, read(path))
        fig.savefig("training.png", dpi=150)
        print("saved training.png")
        plt.show()


if __name__ == "__main__":
    main()
