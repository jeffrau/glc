"""Compare with Barnes et al., Phys. Rev. B 47, 3196 (1993), Eqs. (5) and (8)-(10).

With J⊥ = 1, for a ladder of L rungs:
  energy             ground-state energy per spin, E0/2L = -3/8 - 3/16 J², Eq. (5)
  excited per rung   part of the one-triplet energy E1(k) proportional to L, Eq. (8)
  excited cos l      coefficient of cos(l k) in the rest of E1(k), Eq. (8)
  dispersion l       coefficient of cos(l k) in ω(k) = E1 - E0 = 1 + J cos k + 3/4 J², Eq. (9)
  gap                ω(π), Eq. (10)
The part of E1 proportional to L is E0, and the rest is ω(k). Eq. (8) therefore tests nothing
that Eqs. (5) and (9) do not. GLC also has -1/4 J² cos 2k in ω(k), which Eq. (9) lacks.
Reigrotzki et al., J. Phys.: Condens. Matter 6, 9235 (1994), include it in their Eq. (8) and
point out the difference. It lowers the J² term of the gap from 3/4 to 1/2.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Hopping by l and by -l rungs together give the coefficient of cos(l k).
omega = [[sum(c[n] for r, c in result["hopping"] if abs(r) == l) for n in range(3)] for l in range(3)]
energy = result["energy"]

series = {
    "energy": energy,
    "excited per rung": [2*e for e in energy],  # two spins on a rung
    "gap": [omega[0][n] - omega[1][n] + omega[2][n] for n in range(3)],  # k = π
}
for l in range(2):
    series[f"dispersion {l}"] = series[f"excited cos {l}"] = omega[l]

for row in reference:
    calculated = series[row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
