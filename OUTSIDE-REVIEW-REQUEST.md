# Outside review request: 26/32-circle sum-of-radii certificate (6 Dec 2026)
State: 26 bracket upper 2.671966059066 (Wip 0aeba45d r74); width ~0.036 vs target 1e-6; 32 upper 2.972300000001.
Limiting cell: T=15. Tried and closed: corner refinement, radius-class two-multiplier Lagrangian (0.000 drop), radius-dependent per-cell area bound (est. ~0.0016 < 0.005 threshold, not run).
Asks: (1) replay certify.py independently; (2) a bounding idea for T=15 (SDP/branch on active constraint, or interval B&B) that can cut 0.03.
Files: this directory (README.md, certify.py); scratch /tmp/w6-t15-ideas.

## Replay result (7 Dec 2026, 01:32 UTC)
Independent replay by erdos on a separate run (logs /tmp/erdos-aff26.log, /tmp/erdos-c26.log): certify.py --affine-tail --disks 26 exit 0 (15 transitions -> 2.671966059066) and transition_cycle.py --bins 28 --global-replay exit 0 (limiting case 15 transitions, global upper 2.671966059066). Both match to 12 digits. Ring/radius-class bounds tested for T=15 gain at most ~0.0016, so the bracket width stays 0.036; the request is for a referee of the certificate and for a new T=15 bounding idea.
