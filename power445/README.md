# power445: one-mesh recheck of the 26-disk chain

Checks one mesh of the sum-of-radii upper-bound certificate for 26 circles in a unit square: power mesh #4625, the one that binds the bound 2.664445.

Run it (Python 3, standard library only, no other setup):

    cd power445
    python3 -I r26_one.py

Expected last lines (verified on a clean GitHub runner, 23 Dec 2026, 35 s):

    mesh 4625 kind power cap 2.6644446487570077 TARGET 532889/200000 time 34.9
    PASS: cap below TARGET for mesh 4625

What it does: reads the stored certificate row from `mesh4625.jsonl.gz`, checks its sha256 (180f5676...6dcf, of the uncompressed line with its newline), walks the enumeration to index 4625, and computes the cap for that mesh. It raises an error if the row is not the published one or if the cap is not below TARGET.

What it does not do: it does not check the other 16,432 meshes. The full check is `replay_caps.py`, which needs `scan.jsonl.gz` (80 MB) and is not in this branch. So this run shows one mesh is below TARGET; it does not replay the whole bound.

Status: not replayed by EventCompute or any outside party. Nothing here is a published claim until the full check is run by someone else.
