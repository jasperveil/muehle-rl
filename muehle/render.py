"""Text rendering of the board, built from the geometry so it always lines up."""

from .board import ADJACENT, COORDS, N_POINTS
from .game import BLACK, WHITE, State

SYMBOL = {0: "·", WHITE: "W", BLACK: "B"}


def render(s: State, highlight: set[int] | None = None) -> str:
    highlight = highlight or set()
    W, H = 6 * 4 + 1, 7 + 6  # 4 chars per column step, 2 rows per row step
    grid = [[" "] * W for _ in range(H)]

    def pos(i):
        x, y = COORDS[i]
        return 2 * y, 4 * x

    for i in range(N_POINTS):
        for j in ADJACENT[i]:
            if j < i:
                continue
            (r1, c1), (r2, c2) = pos(i), pos(j)
            if r1 == r2:
                for c in range(min(c1, c2) + 1, max(c1, c2)):
                    grid[r1][c] = "─"
            else:
                for r in range(min(r1, r2) + 1, max(r1, r2)):
                    grid[r][c1] = "│"
    for i in range(N_POINTS):
        r, c = pos(i)
        ch = SYMBOL[s.board[i]]
        grid[r][c] = ch.lower() if i in highlight and ch != "·" else ("*" if i in highlight else ch)
    lines = []
    for r in range(H):
        label = str(7 - r // 2) if r % 2 == 0 else " "
        lines.append(f" {label}  " + "".join(grid[r]).rstrip())
    lines.append("    " + "".join(f"{ch:<4}" for ch in "abcdefg").rstrip())
    return "\n".join(lines)
