"""Finer price rounding (FINE = 10*SCALE) for meshes 452 (plain) and 4625 (power).

What this script finds out, and why it does not write gen_scan_finer.jsonl.gz:

A record in scan.jsonl.gz is [kind, data]:
  plain: {"prices": [...], "angles": [...]}       (dual prices per budget row, angles per incidence)
  power: [p, x, data]                              (p: prices * 10**12, x: angles, data: per-side blocks)
These are certificate numbers that an external optimizer produced for the mesh's incidence system.
Nothing in this folder generates them: verify.py says "Uses no numerical optimizer", and
certify.py, check_power.py, shared_power.py and replay_caps.py only check them.
Neither checker reads SCALE or the inventory prices. v.certify uses incidence(faces, ...)
and check_power/shared_power use h, budget and incidence. So finer rounding cannot change any field
of a record. It changes only the census: which meshes are enumerated, and so which line index
each mesh gets.

Fields:
  regenerable from the inventory: the mesh itself (corners, word, inner, faces) at a given index,
                                  under either rounding; kind is fixed by the stored record
  not regenerable here:           plain prices and angles; power p, x and the side blocks
So no record is recomputed, and gen_scan_finer.jsonl.gz is not written.

What the script does run:
  (1) reads lines 452 and 4625 of scan.jsonl.gz unchanged;
  (2) rebuilds the mesh at those indices exactly as replay_caps.cases does (SCALE rounding);
  (3) re-enumerates with prices rounded at FINE and budget*FINE, which is a monkeypatch of
      v.multisets inside this process only (verify.py is not edited), and reports the index of
      each of the two meshes there, or that it is gone;
  (4) prints the certified cap for each stored record, computed the same way as replay_caps.check.
"""
import gzip, json, os, sys, time
from collections import Counter, defaultdict
from itertools import combinations_with_replacement

import verify as v
from mixed445 import certify

TARGETS = {452: 'plain', 4625: 'power'}
FINE = 10 * v.SCALE


def fine_multisets(count, boundary_angles, corner, budget, slack):
    """verify.multisets with SCALE replaced by FINE in the price line only."""
    minimum = 3 + corner
    types = []
    for degree in range(minimum, v.N + 3):
        price = slack(degree, boundary_angles, corner) * FINE // 1
        if price <= budget:
            types.append((degree, price))
    groups = defaultdict(list)
    for pattern in combinations_with_replacement(types, count):
        cost = sum(price for _, price in pattern)
        if cost <= budget:
            degrees = tuple(degree for degree, _ in pattern)
            groups[sum(degrees)].append((degrees, cost))
    return groups


def meshes(scale):
    """Yield (index, corners, word, inner, faces) in replay_caps.cases order."""
    i = 0
    for cs, ss, inner in v.inventories(16, v.budget * scale, v.slack):
        for prof, corners, word, rim in v.screen(cs, ss, inner):
            for faces in v.disks(rim, inner):
                assert list(corners) == [0, 4, 8, 12] and list(prof) == [4] * 4
                yield i, corners, word, inner, faces
                i += 1


def key(m):
    _, corners, word, inner, faces = m
    return (tuple(corners), tuple(word), tuple(inner), tuple(map(tuple, faces)))


def cap_of(mesh, line):
    """Same computation as replay_caps.check."""
    index, corners, word, inner, faces = mesh
    kind, data = json.loads(line)
    assert kind in ('plain', 'power')
    if kind == 'plain':
        cap = v.certify(v.incidence(faces, corners, word, inner), data)
    else:
        cap = certify(([4] * 4, list(corners), word, inner, faces), data)
    below = cap < v.ball(v.TARGET)
    try: cs = float(cap.mid())
    except Exception:
        try: cs = float(cap)
        except Exception: cs = str(cap)
    return kind, cs, below


def main():
    if not __debug__: raise RuntimeError('Enable assertions')
    t0 = time.time()
    # (1) the stored lines, unchanged
    lines = {}
    with gzip.open('scan.jsonl.gz', 'rt') as f:
        for i, line in enumerate(f):
            if i in TARGETS: lines[i] = line
            if len(lines) == len(TARGETS): break
    for i, want in TARGETS.items():
        kind = json.loads(lines[i])[0]
        assert kind == want, (i, kind, want)
        print(f"line {i}: kind {kind}, {len(lines[i])} bytes, read unchanged", flush=True)

    # same setup as replay_caps __main__ (fills v.table, which screen uses)
    import jointdegree, rimfloor  # noqa: F401
    v.price.cache_clear()
    assert v.table[4, 5, 5] == 500000 and v.table[4, 5, 6] == 400000
    print(f"setup {time.time()-t0:.1f}s", flush=True)

    # (2) the meshes at these indices under SCALE rounding
    coarse = {}
    for m in meshes(v.SCALE):
        if m[0] in TARGETS: coarse[m[0]] = m
        if m[0] >= max(TARGETS): break
    print(f"coarse census to {max(TARGETS)} {time.time()-t0:.1f}s", flush=True)

    # (3) the same meshes under FINE rounding
    v.multisets = fine_multisets  # inventories looks up the module global
    want = {key(m): i for i, m in coarse.items()}
    found, at_index, n = {}, {}, 0
    limit = int(os.environ.get('GEN_SCAN_FINE_LIMIT', '0')) or None
    for m in meshes(FINE):
        n = m[0] + 1
        if m[0] in TARGETS: at_index[m[0]] = key(m)
        i = want.get(key(m))
        if i is not None: found[i] = m[0]
        if len(found) == len(want) and len(at_index) == len(TARGETS): break
        if limit and n >= limit: break
    exhausted = len(found) < len(want) and not (limit and n >= limit)
    print(f"fine census scanned {n} meshes{' (all)' if exhausted else ''} {time.time()-t0:.1f}s", flush=True)
    for i in TARGETS:
        if i in found:
            print(f"mesh {i}: at FINE rounding it is mesh {found[i]}"
                  f"{'' if found[i] == i else ' (index moved)'}; record fields unchanged")
        elif exhausted:
            print(f"mesh {i}: removed by FINE rounding, no record needed")
        else:
            print(f"mesh {i}: not found in the first {n} FINE meshes (limit hit)")

    # (4) certified caps from the stored records, as replay_caps.check does
    for i in TARGETS:
        t = time.time()
        kind, cs, below = cap_of(coarse[i], lines[i])
        print(f"mesh {i} {kind}: cap {cs} below TARGET {v.TARGET}: {below} ({time.time()-t:.1f}s)", flush=True)

    print("gen_scan_finer.jsonl.gz not written: prices/angles (plain) and p/x/side blocks (power)"
          " come from an optimizer that is not in this folder, and they do not depend on rounding.")
    print(f"total {time.time()-t0:.1f}s")


if __name__ == '__main__':
    main()
