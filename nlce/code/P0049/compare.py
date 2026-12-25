"""Compare with Figs. 1, 4 and 5(a) of Thompson and Singh, Phys. Rev. E 99, 032129 (2019).

  undiluted   Fig. 1, all sites occupied. Structure factor S (f1a) and susceptibility χ (f1b)
              against h, summed through clusters of n bonds.
  ratios      Fig. 4 (Fig. 3 in arXiv:1811.05504), a_n/a_{n-1} against 1/n, where a_n is the
              contribution to S of the clusters of n sites. In Eq. (4) it is the coefficient of pⁿ,
              for a fraction p of occupied sites.
  half        Fig. 5(a), magnetization M against h_L at p = 1/2, Σ_n a_n pⁿ through n = 10 sites.
The column "power" is n.

The lowest curve of Fig. 1(b), which the caption gives as n = 1, is that of a single spin, χ = 1/h.
With the sign of Eq. (11) a positive h_L makes M negative, and the figure shows it positive.
The last two lines printed test these.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

p = 1/2  # Fig. 5(a)
single_spin, reversed_sign = [], []
for row in reference:
    n, a = int(row["power"]), result[row["setting"]]
    source, tolerance = float(row["source"]), float(row["tolerance"])
    if row["model"] == "undiluted":
        calculated = sum(a[:n+1])  # a[0] is a single spin, without bonds.
    elif row["model"] == "ratios":
        calculated = a[n-1]/a[n-2]  # a[0] is n = 1.
    else:
        calculated = sum(p**size*term for size, term in enumerate(a[:n], start=1))
        reversed_sign.append(abs(-calculated - source) <= tolerance)
    if row["observable"] == "f1b_n1":
        single_spin.append(abs(a[0] - source) <= tolerance)

    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("As single spins,", sum(single_spin), "of", len(single_spin), "points of Fig. 1(b) would agree")
print("With M reversed,", sum(reversed_sign), "of", len(reversed_sign), "magnetizations would agree")
