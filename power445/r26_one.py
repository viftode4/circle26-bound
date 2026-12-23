"""Recheck one mesh of the 26-disk chain: power mesh #4625.

Run from this directory, no other setup:

    python3 -I r26_one.py

It enumerates the meshes in the same order as replay_caps.py until mesh 4625,
checks that the stored certificate row is the published one (sha256 below),
then computes the cap for that mesh. A pass prints the cap, which must be
below TARGET; a failed check raises an error instead.

It does not check the other 16,432 meshes. The full check is replay_caps.py,
which needs scan.jsonl.gz (80 MB), not included here.
"""
import sys, os, gzip, hashlib, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import jointdegree, rimfloor  # noqa: F401  (imported as replay_caps.py does)
import replay_caps as R, verify as v

TARGET_INDEX = 4625
ROW_SHA256 = "180f56765e3c27852537ed21cfa95fc47a0d647697cd3515e2f449ee9c4b6dcf"


def stored_row():
    with gzip.open("mesh4625.jsonl.gz", "rt") as stream:
        line = stream.readline()  # keeps the trailing newline, as in scan.jsonl.gz
    digest = hashlib.sha256(line.encode()).hexdigest()
    assert digest == ROW_SHA256, ("row is not the published one", digest)
    return line


def find(target, line):
    count = 0
    for cs, ss, inner in v.inventories(16, v.budget * v.SCALE, v.slack):
        for prof, corners, word, rim in v.screen(cs, ss, inner):
            for faces in v.disks(rim, inner):
                assert list(corners) == [0, 4, 8, 12] and list(prof) == [4] * 4
                if count == target:
                    return (count, corners, word, inner, faces, line)
                count += 1
    raise SystemExit("mesh %d not found" % target)


if __name__ == "__main__":
    assert v.table[4, 5, 5] == 500000 and v.table[4, 5, 6] == 400000
    v.price.cache_clear()
    t0 = time.time()
    task = find(TARGET_INDEX, stored_row())
    kind, cap, idx = R.check(task)  # raises ArithmeticError if cap >= TARGET
    print("mesh", idx, "kind", kind, "cap", cap, "TARGET", v.TARGET,
          "time", round(time.time() - t0, 1), flush=True)
    print("PASS: cap below TARGET for mesh", idx, flush=True)
