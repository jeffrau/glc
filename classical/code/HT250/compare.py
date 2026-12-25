"""Compare with Roder, Adler and Janke, cond-mat/9905255 (1999), Tables 1 and 2.

In powers of k = 2βJ1, with averages over the bonds,
    -βf = [ln Z] = ln[2 cosh(βJ1) cosh(βJ2)] + Σ a_n kⁿ   (pressure, Table 1),
    χ = [<(Σ_i σ_i)²>]/V = 1 + Σ b_n kⁿ                    (chi, Table 2).
The model binaryR has J2/J1 = R.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# ln cosh x = x²/2 - x⁴/12 + x⁶/45 - 17x⁸/2520 + 31x¹⁰/14175 - ...
ln_cosh = {0: 0, 2: Fraction(1, 2), 4: -Fraction(1, 12), 6: Fraction(1, 45),
           8: -Fraction(17, 2520), 10: Fraction(31, 14175)}

N = 1023  # Sites in the repeating pattern of the bonds J1 and J2.
series = {}
for ratio in (1, 2, 4, 10):
    average = {}
    for quantity in ("ln Z", "T chi"):
        uniform = [Fraction(c) for c in result["uniform"][quantity]]  # J1 on every bond
        if ratio == 1:
            average[quantity] = uniform
        else:
            # N times the pattern plus once the uniform lattice (see reproduce.py).
            # This is the exact average over random bonds through order 6.
            pattern = [Fraction(c) for c in result[str(ratio)][quantity]]
            average[quantity] = [(N*p + u)/(N + 1) for p, u in zip(pattern, uniform)]
    # The series are in βJ1 = k/2. Half of the two bonds per site are J1 and half are J2.
    series[f"binary{ratio}", "pressure"] = {
        n: (average["ln Z"][n] - c*(1 + ratio**n)) / 2**n
        for n, c in ln_cosh.items() if n < len(average["ln Z"])}
    series[f"binary{ratio}", "chi"] = [c/2**n for n, c in enumerate(average["T chi"])]

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
