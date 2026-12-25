"""Compare with Zheng, Oitmaa and Hamer, Phys. Rev. B 75, 184418 (2007), Table I.

The table has the gap E(λ) of the α boson at (π, 0) and of the β boson at (0, 0). Near
E ~ (λc - λ)^ν its logarithmic derivative E'/E has a pole at λc with residue ν.
"Unbiased" columns give the pole and residue of the [m/n] Padé approximant of E'/E, which
uses the gap to order m + n + 1. "Biased" columns fix the pole at λc = 1: the residue is
the [m/n-1] approximant of (λ - 1) E'/E at λ = 1, which uses the gap to order m + n.

The paper does not say which pole it lists when there are several. Here it is the one
nearest λ = 1. When that pole is complex, the real parts are compared.

The values disagree. The one match, the residue of β [0/2], means nothing: a complex pair
of poles with a constant numerator always has imaginary residues. The last line printed is
for Eq. (30) without its terms in sin θ and sin 2θ. Those series reproduce the table, except
for the last digit of the biased residue of β [0/2].
"""
import csv
import json
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def table_entry(gap, observable, m, n):
    gap = glc.Series(gap)
    if observable == "biased":
        derivative = gap.derivative()/gap
        minus_one = glc.Series([-1, 1] + [0]*(derivative.order - 1))  # λ - 1
        return (minus_one*derivative).pade(m, n - 1).evaluate(1).real
    fit = gap.dlog_pade(m, n)
    pole = min(fit.poles, key=lambda p: abs(p - 1))
    value = pole if observable == "pole" else glc.pade_residue(fit, pole)
    return value.real

without_sine = 0
for row in reference:
    boson, label = row["model"].split()  # for example alpha [3/2]
    m, n = map(int, label.strip("[]").split("/"))
    source, tolerance = float(row["source"]), float(row["tolerance"])
    calculated = table_entry(result[boson], row["observable"], m, n)
    other = table_entry(result["without sine terms"][boson], row["observable"], m, n)
    without_sine += abs(other - source) <= tolerance

    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("Without the sine terms,", without_sine, "of", len(reference), "agree")
