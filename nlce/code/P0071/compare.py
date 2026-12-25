"""Compare with Fig. 12 of Bradley, Zhang, Oitmaa and Singh, arXiv:2303.03550 (2023).

Magnetization at 7 T in emu/mol. Half of the spins are free and the other half form a
triangular lattice in second order, Eq. (19),
    M = (3 M2 - 5 M1)/2 + M1/2,
with M1 the moment of one spin and M2 that of a pair. A spin has three pairs, so the sum
through two sites is M1 + 3 (M2 - 2 M1) = 3 M2 - 5 M1.
"""
import csv
import json

mu_B = 9.2740100783e-21  # emu
N_A = 6.02214076e23

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

M = {}
for name, run in result.items():
    for T, free, coupled in zip(run["T"], run["one site"], run["two sites"]):
        M[name, T] = N_A * run["g"]*mu_B * (coupled + free)/2

for row in reference:
    calculated = M[row["model"], float(row["x"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
