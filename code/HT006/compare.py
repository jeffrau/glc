"""Compare with Furusaki et al., Phys. Rev. B 52, 15930 (1995), Tables I-IV.

The tables list u(l,m) and χ(l,m), which give the energy and susceptibility per spin,
    S = 1/2:  u = (J/4) Σ u(l,m) (βJ/4)^l p^m,   χ = βμ² Σ χ(l,m) (βJ/4)^l p^m
    S = 1:    u =  J    Σ u(l,m) (βJ/2)^l p^m,   χ = βμ² Σ χ(l,m) (βJ/2)^l p^m
In reference.csv the sum over m is done at J = μ = 1 and p = 0, 1/2 or 1, and "power" is the
power of β: l for the energy and l + 1 for the susceptibility. The factors 1/4 and 1/2 are
included, so the values are the coefficients that GLC returns.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    calculated = result[row["model"]][row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
