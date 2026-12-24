"""Vacuum-normalized Néel path amplitudes in Appendix B."""
import csv
import math
import json

with open("result.json") as f:
    raw = json.load(f)
with open("reference.csv") as f:
    refs = list(csv.DictReader(f))

expected = [(1, '2'), (1, '3,1'), (2, '4'), (2, '5,1'), (2, '5,3,2'), (2, '6,4,3,1'), (3, '2'), (3, '6'), (3, '3,1'), (3, '4,2'), (3, '5,3'), (3, '7,1'), (3, '4,3,1'), (3, '7,3,2'), (3, '7,5,4'), (3, '5,4,2,1'), (3, '8,6,5,1'), (3, '8,4,3,1'), (3, '8,6,5,3,2'), (3, '9,7,6,4,3,1')]
if sorted((int(r["power"]), r["walls"]) for r in refs) != sorted(expected):
    raise ValueError("Missing or duplicate published coefficient")

rows = []
for r in refs:
    n = int(r["power"])
    values = []
    for length in (10,12):
        pref = str(length)+":"
        # Divide the vacuum coherence by the vacuum probability as formal series.
        vacuum = raw[pref]
        coherence = raw[pref+r["walls"]]
        b = []
        for i in range(n+1):
            b.append((coherence[i]-sum(vacuum[i-j]*b[j] for j in range(i)))/vacuum[0])
        values.append(b[n])
    if not all(map(math.isfinite, values)) or abs(values[0]-values[1])>1e-12:
        raise ValueError("Boundary length dependence")
    rows.append(dict(**r,actual=values[1],difference=values[1]-int(r["coefficient"])))
with open("comparison.csv","w") as f:
    out = csv.DictWriter(f,fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
