"""Compare with Herz, Schäfer, Gonzalez and Luitz, arXiv:2607.24679, Figs. 9(b), 12(a) and 12(b).

The lines show the heat capacity per spin after Euler resummation, for up to 12 triangles
(solid) and 11 (dashed or dotted). The paper does not say where the resummation starts.
Averaging the sums S_m through m triangles with binomial weights,
    C_n = 2^-(n-1) Σ_{m=1..n} binomial(n-1, m-1) S_m,
fits both curves of Figs. 9(b) and 12(a) and is therefore used here. Since this rule is
inferred, no reading is graded. The curves of Fig. 12(b) do not fit at the printed orders.
They are those of 6 and 5 triangles, as the last lines show.
Other columns: "alternate" starts the average at S_2, and "bare" is S_n itself.
"""
import csv
import json
from math import comb
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def euler(S, n, start=1):
    """Binomial average of S_start ... S_n."""
    steps = n - start
    return sum(comb(steps, k)*S[start + k] for k in range(steps + 1)) / 2**steps

largest = {}
for row in reference:
    n = int(row["power"])
    run = result[row["model"]]
    # Sums through 0, 1, 2, ... triangles at this temperature.
    S = np.cumsum(np.array(run["C"])[:, run["T"].index(float(row["x"]))])
    calculated = euler(S, n)
    source = float(row["source"])
    row.update(actual=calculated, residual=calculated - source, alternate=euler(S, n, start=2),
               bare=S[n], status="ungraded")

    tests = [n, n - 6] if row["model"] == "f12b" else [n]
    for m in tests:
        key = row["model"], n, m
        largest[key] = max(largest.get(key, 0), abs(euler(S, m) - source))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print("Largest differences:")
for (panel, printed, n), difference in largest.items():
    print(f"  {panel}, curve labelled {printed}, with {n} triangles: {difference:.1e}")
