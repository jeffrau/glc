"""Compare with Collins, Phys. Rev. B 4, 1588 (1971), Tables I and II, pp. 1590-1591.

The tables give <ω²>, 1/<ω²> and <ω⁴> as series in β|J|, each divided by its first term.
With <ωᵖ> = 2 M_(p-1)/χ the factor 2 drops out. The model name is lattice, S and the sign of J,
1 for the ferromagnet (Table I) and -1 for the antiferromagnet (Table II).

The third-order terms of <ω²> and 1/<ω²> disagree in every case. The erratum, Phys. Rev. B 9,
4996 (1974), replaces 24zX² by 12X² in the formula for b₃ on p. 1593, X = S(S+1), and says that
the tables change too, without new values. The corrected formula gives the values found here.
The table has -1.583 for sc, S = 1/2 and J > 0. The old formula gives +1.583, and so does the
reciprocal in the same table.
The printed 903.56 is 903.5667 cut off instead of rounded.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def ratio(a, b, terms):
    """Series a/b divided by its first term. Both a and b start at order β."""
    a, b = ([x/s[1] for x in s[1:terms + 1]] for s in (a, b))
    c = []
    for n in range(terms):
        c.append(a[n] - sum(c[j]*b[n - j] for j in range(n)))
    return c

calculated = {}
for model, r in result.items():
    calculated[model, "M2"] = ratio(r["M1"], r["chi"], 4)
    calculated[model, "inverse"] = ratio(r["chi"], r["M1"], 4)
    calculated[model, "M4"] = ratio(r["M3"], r["chi"], 2)

for row in reference:
    value = calculated[row["model"], row["observable"]][int(row["power"])]
    residual = value - float(row["source"])
    row.update(actual=value, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
