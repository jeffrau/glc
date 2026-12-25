"""Compare with the curves in Khatami, Helton and Rigol, Phys. Rev. B 85, 064401 (2012).

  chi  uniform susceptibility per spin, Figs. 4 and 6
  Cv   heat capacity per spin, Fig. 7
  S    entropy per spin, inset of Fig. 7
with J = k_B = 1. A curve is the sum through five or six squares (the column "power"), either bare or
after one or two cycles of Wynn's algorithm. The captions give two cycles for Fig. 4, and for the
others bare sums at J' = 0 and 0.25 and one cycle at larger J'.

The insets show the kagome lattice without the free spins. There is one free spin for every
three spins of the kagome lattice, so the average per spin is P = (3 P_kagome + P_free)/4.
"""
import csv
import json
from math import log

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def wynn(sums, cycles):
    """ε_k(n) = ε_{k-2}(n+1) + 1/[ε_{k-1}(n+1) - ε_{k-1}(n)], starting from the sums ε_0(n).
    A cycle is two steps, and shortens the sequence by two."""
    before, epsilon = [0]*len(sums), sums
    for _ in range(2*cycles):
        before, epsilon = epsilon, [e + 1/(t - s) for e, s, t in zip(before[1:], epsilon, epsilon[1:])]
    return epsilon[-1]

for row in reference:
    run, n, T = result[row["model"]], int(row["power"]), float(row["x"])
    at = run["T"].index(T)
    sums = [values[at] for values in run[row["series"]][:n+1]]  # through 0, 1, ..., n squares
    if row["method"] == "bare":
        calculated = sums[n]
    else:
        calculated = wynn(sums, cycles=int(row["method"][-1]))  # wynn1 or wynn2

    if "kagome" in row["observable"]:
        free = {"chi": 1/(4*T), "S": log(2), "Cv": 0}
        calculated = (4*calculated - free[row["series"]])/3

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
