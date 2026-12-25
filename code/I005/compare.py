"""Compare with Singh, Phys. Rev. B 53, 11582 (1996).

Each excitation hops between cells of two sites, so ε(q) = Σ_m t_m cos(2mq).

  sq0, sq2  coefficients of 1 and cos 2q in 16 ε(q)² for the spinon, Eq. (2)
  t(r)      coefficient of cos(rq) in the magnon energy, Table I for spin 1 and
            Table II for spin 3/2. It is the sum of the amplitudes for hopping by ±r.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for name in ("neel_chain_2", "neel_chain_3"):
    for m, t in result[name]:
        if m >= 0:
            series[name, f"t({2*m})"] = (2 if m else 1) * np.array(t)

# Square the spinon energy as a series in λ and in exp(2iq).
square = {}
for m, a in result["spinon"]:
    for n, b in result["spinon"]:
        square[m+n] = square.get(m+n, 0) + 16*np.convolve(a, b)[:13]
series["spinon", "sq0"] = square[0]
series["spinon", "sq2"] = 2*square[1]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
# Eq. (2) has no higher harmonics.
print("Largest coefficient of cos 4q and above:",
      max(2*abs(c).max() for m, c in square.items() if m > 1))
