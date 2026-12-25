"""Compare with Reigrotzki, Tsunetsugu and Rice, J. Phys.: Condens. Matter 6, 9235 (1994).

All energies are in units of J⊥.
  rung_isotropic  two legs. Energy per rung, Eq. (6), "dispersion l" the coefficient of cos(l k)
                  in ω(k), Eq. (8), and the gap ω(π), Eq. (9).
  open4           four legs with J⊥' = J⊥. Energy, Eq. (22), and the coefficients of cos(l k) in
                  ω(k) for the odd and even triplet, Eqs. (23) and (24).
  two_ladders     four legs, second order in J and J⊥' together. Energy per rung, Eq. (19), and
                  ω∓(k) = mean(k) ∓ half_splitting(k), Eq. (20), with - for odd parity.
                  "central^i" marks the terms with J⊥'^i. The power is the total degree.

Two equations disagree.
  Eq. (22) is said to be the energy per spin, E/4L. Its right-hand side is the energy per rung:
  its first term is the lowest level of one rung in Eq. (21). GLC's energy per spin is a quarter
  of it.
  Eq. (23) has -0.469 cos 2k at second order and GLC has -0.528. The paper's number is what
  remains without the paths through the upper odd triplet. They contribute -1/(12√2) = -0.059 to
  cos 2k and the same to the constant term, where the paper does include them.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def cosine(hopping, l, n):
    """Coefficient of cos(l k) at order n. Hopping by l and by -l rungs add up."""
    return sum(series[n] for r, series in hopping if abs(r) == l)

for row in reference:
    n = int(row["power"])
    if row["model"] == "rung_isotropic":
        run = result["two legs"]
        if row["observable"] == "energy":
            calculated = run["energy"][n]
        elif row["observable"] == "gap":
            calculated = sum((-1)**l * cosine(run["hopping"], l, n) for l in range(4))
        else:  # for example "dispersion 2"
            calculated = cosine(run["hopping"], int(row["observable"][-1]), n)
    elif row["model"] == "open4":
        if row["observable"] == "energy_per_spin":
            calculated = result["odd"]["energy"][n]/4
        else:  # for example "odd cos2"
            parity, harmonic = row["observable"].split()
            calculated = cosine(result[parity]["hopping"], int(harmonic[-1]), n)
    else:  # for example "mean central^2 cos0"
        quantity, central, harmonic = row["observable"].split()
        v = []
        for r in [-1, 0, 1]:  # J⊥' = r J
            run = result[f"r={r}"]
            if quantity == "energy_per_rung":
                v.append(run["energy"][n])
            else:
                hopping = run["within a ladder" if quantity == "mean" else "between ladders"]
                v.append(cosine(hopping, int(harmonic[-1]), n))
        # Coefficients of r⁰, r¹ and r².
        calculated = [v[1], (v[2] - v[0])/2, (v[2] + v[0])/2 - v[1]][int(central[-1])]

    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# Second-order terms of Eq. (23) with and without the paths through the upper odd triplet.
for l in (0, 2):
    print(f"odd cos{l}: all paths {cosine(result['odd']['hopping'], l, 2):.4f},",
          f"without the upper triplet {cosine(result['both odd']['hopping'], l, 2):.4f}")
