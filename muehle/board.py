"""Board geometry for Mühle (Nine Men's Morris).

The 24 points sit on three concentric squares ("rings"). Point index is
``8 * ring + k``: ring 0 is the outer square, ring 2 the inner one, and ``k``
runs clockwise from the top-left corner (even ``k`` = corner, odd ``k`` =
midpoint of a side). Midpoints connect to the same midpoint on the
neighbouring ring.

Labels use the usual algebraic notation: columns a-g, rows 1-7, with a7 at
the top left.
"""

N_POINTS = 24


def _ring_xy(ring: int, k: int) -> tuple[int, int]:
    lo, hi = ring, 6 - ring
    return [(lo, lo), (3, lo), (hi, lo), (hi, 3), (hi, hi), (3, hi), (lo, hi), (lo, 3)][k]


# (x, y) on a 7x7 grid, y = 0 is the top row.
COORDS: tuple[tuple[int, int], ...] = tuple(_ring_xy(i // 8, i % 8) for i in range(N_POINTS))
LABELS: tuple[str, ...] = tuple("abcdefg"[x] + str(7 - y) for x, y in COORDS)
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}


def _neighbours(i: int) -> tuple[int, ...]:
    ring, k = divmod(i, 8)
    out = [8 * ring + (k + 1) % 8, 8 * ring + (k - 1) % 8]
    if k % 2 == 1:
        if ring > 0:
            out.append(i - 8)
        if ring < 2:
            out.append(i + 8)
    return tuple(sorted(out))


ADJACENT: tuple[tuple[int, ...], ...] = tuple(_neighbours(i) for i in range(N_POINTS))


def _mills() -> tuple[tuple[int, int, int], ...]:
    out = []
    for ring in range(3):
        for k in (0, 2, 4, 6):
            out.append(tuple(sorted(8 * ring + (k + d) % 8 for d in range(3))))
    for k in (1, 3, 5, 7):
        out.append((k, k + 8, k + 16))
    return tuple(out)


MILLS: tuple[tuple[int, int, int], ...] = _mills()
MILLS_BY_POINT: tuple[tuple[tuple[int, int, int], ...], ...] = tuple(
    tuple(m for m in MILLS if i in m) for i in range(N_POINTS)
)
