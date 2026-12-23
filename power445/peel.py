"""Enumerate disks by deleting a degree 2 or 3 rim vertex."""

from functools import lru_cache
from itertools import product
from collections import Counter


@lru_cache(None)
def parts(inner):
    return [
        (tuple(sorted(a.elements())), tuple(sorted((counts - a).elements())))
        for counts in [Counter(inner)]
        for sizes in product(*(range(n + 1) for n in counts.values()))
        for a in [Counter(dict(zip(counts, sizes)))]
    ]


def lift(faces, labels):
    return tuple(tuple(labels[i] for i in t) for t in faces)


@lru_cache(250000)
def disks(rim, inner):
    n = len(rim)
    assert sum(rim) + sum(inner) == 4 * n + 6 * len(inner) - 6
    if n == 2:
        return ((),) if not inner and rim == (1, 1) else ()
    low = min(rim)
    if low < 2 or max(rim + inner) >= n + len(inner):
        return ()
    assert low <= 3  # Euler and <6 positive interior curvature units
    shift = rim.index(low)
    idx = tuple(range(shift, n)) + tuple(range(shift))
    r = rim[shift:] + rim[:shift]
    base = (r[1] - 1,) + r[2:-1] + (r[-1] - 1,)
    ids = tuple(range(n, n + len(inner)))
    if low == 2:
        return tuple(
            lift(f, idx[1:] + ids) + ((idx[-1], idx[0], idx[1]),)
            for f in disks(base, inner)
        )
    out = []
    for d in sorted(set(inner)):
        j = inner.index(d)
        for f in disks((d - 1,) + base, inner[:j] + inner[j + 1 :]):
            out.append(
                lift(f, ids[:1] + idx[1:] + ids[1:])
                + ((idx[-1], idx[0], n), (idx[0], idx[1], n))
            )
    # Here every original boundary degree is at least three. Neither
    # subdisk can be just an edge (old degree two at its outer end).
    # If a subdisk has no interior, only the adjacent ends of the new
    # edge could be ears. A triangulated polygon needs two nonadjacent
    # ears, or is a triangle and has a third ear. Both are impossible.
    if len(inner)<2:
        return tuple(out)
    for j in range(3, n - 2):
        if r[j]<5:
            continue
        for left, right in parts(inner):
            if not left or not right:
                continue
            x = 4 * j + 6 * len(left) - 6 - sum(left) - sum(base[: j - 1])
            y = r[j] - 1 - x
            if x < 2 or y < 2:
                continue
            first = disks(base[: j - 1] + (x,), left)
            if not first:
                continue
            second = disks((y,) + base[j:], right)
            for f, g in product(first, second):
                out.append(
                    lift(f, idx[1 : j + 1] + ids[: len(left)])
                    + lift(g, idx[j:] + ids[len(left) :])
                    + ((idx[-1], idx[0], idx[j]), (idx[0], idx[1], idx[j]))
                )
    return tuple(out)
