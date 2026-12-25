"""Compare with Campostrini et al., Phys. Rev. E 65, 066127 (2002), Eq. (12).

The equation extends the series of an earlier paper for
    χ_4 = Σ <s_0 s_x2 s_x3 s_x4>_c,  Eq. (11),
in powers of v = tanh β. The sum is the fourth derivative of log Z per site in a field h, for a
term h Σ_i s_i in the exponent.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Insert β = atanh v = v + v³/3 + v⁵/5 + ... into c0 + β(c1 + β(c2 + ...)), from the inside out.
c = [Fraction(x) for x in result["chi4"]]
series = [0]*len(c)
for coefficient in reversed(c):
    times_beta = [sum(series[n-i]/i for i in range(1, n + 1, 2)) for n in range(len(c))]
    series = [coefficient + times_beta[0], *times_beta[1:]]

for row in reference:
    calculated = series[int(row["power"])]
    residual = calculated - int(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
