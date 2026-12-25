"""Compare with Müller et al., Phys. Rev. B 96, 174419 (2017).

The inverse susceptibility (Fig. 5), the heat capacity (Fig. 8) and the Curie temperature
(Table I) of the spin-1/2 pyrochlore ferromagnet, all from [5/6] Padé approximants P/Q in β.
The figures are drawn against T/[S(S+1)], which is T/(3/4) here.
The Curie temperature is where the susceptibility diverges, at the smallest β > 0 with Q(β) = 0.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

P, Q = {}, {}
for name, pade in result.items():
    P[name] = np.polynomial.Polynomial(pade["numerator"])
    Q[name] = np.polynomial.Polynomial(pade["denominator"])

zeros = Q["susceptibility"].roots()
Tc = 1/min(z.real for z in zeros if z.real > 0 and abs(z.imag) < 1e-10)

for row in reference:
    if row["observable"].startswith("Table I"):
        calculated = Tc
    else:
        beta = 1/(0.75*float(row["x"]))
        if row["observable"].startswith("Fig 5"):
            calculated = Q["susceptibility"](beta)/P["susceptibility"](beta)
        else:
            calculated = P["heat capacity"](beta)/Q["heat capacity"](beta)

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
