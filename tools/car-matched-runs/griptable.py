import json, sys
import numpy as np
from pathlib import Path
laps = {}
for n in sys.argv[1:]:
    run = Path("results/dryrun")/n
    rows = [json.loads(l) for l in open(run/"trajectories/index.jsonl")]
    changes = [json.loads(l) for l in open(str(run)+".conditions.jsonl")]
    t = {r["attempt_id"]: r["duration"] for r in rows if r["outcome"] == "success"}
    laps[n] = t
    after = [t[i] for i in t if i >= 9]
    before = [t[i] for i in t if 6 <= i < 9]
    print(f"{n}: {len(t)}/{len(rows)} finished | laps 6-8 median {np.median(before):.1f} | laps 9+ median {np.median(after):.1f}, best {min(after):.1f}, last 5 median {np.median(after[-5:]):.1f}")
    print("  changes:", changes)
names = list(laps)
for a in names:
    for b in names:
        if "v11" in a and "bike" in b:
            c = [i for i in laps[a] if i in laps[b] and i >= 9]
            print(f"{a} faster than {b} on {sum(laps[a][i] < laps[b][i] for i in c)} of {len(c)} laps after the drop")
