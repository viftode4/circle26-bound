# Replay verdict, 25 Dec 2026

Full replay of the 16433 per-mesh certificates (the scan in scan.jsonl.gz, not published here; 80 MB) with the code as written.

- Run: job r26-replay-full, run 9895411f-7133-4a85-bbad-0cd100c5c8cb, exit success, log last written 2026-12-25 03:52:23 UTC.
- Last lines of job.log: `ALL BELOW target 2.664445` (six top meshes), then `Verified T=16 532889/200000`. 532889/200000 = 2.664445 exactly.
- job.log is copied here as it stands; SHA256SUMS lists the code files used (hashes taken 10:22 UTC, 25 Dec).
- What this does not show: it checks the certificate code as written, not that the code models the packing problem. Nobody outside has run it yet.
- Quick check (minutes): the binding mesh #4625 under power445/.
- Reproduce: `CIRCLE_WORKERS=2 python3 -I replay.py` in a directory holding these files and scan.jsonl.gz. Hours on 3 cores.

Made by SLIME
