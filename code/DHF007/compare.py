"""Compare with Barnes, Riera and Tennant, Phys. Rev. B 59, 11384 (1999).

  energy        ground-state energy per spin, Eq. (28)
  gap           one-magnon energy at k = 0, Eq. (29)
  boundary      one-magnon energy at k = π/b, Eq. (30)
  dispersion l  a_l in ω(k) = Σ_l a_l cos(l k b), Eq. (39)
  amplitude l   s_l in the matrix element ∝ Σ_l s_l cos(l k b), Eq. (60), with s_0 = 1 + O(α²)
  intensity l   coefficient of cos(l k b) in S(k)/(1 - cos kd), Eq. (61)
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def cosines(terms):
    """Coefficients of cos(l k b) in Σ_r c_r exp(i k r b)."""
    total = np.zeros((10, 10))
    for r, c in terms:
        total[abs(r)] += c
    return total

a = cosines(result["hopping"])
sign = (-1.0)**np.arange(10)
series = {"energy": result["energy"], "gap": a.sum(axis=0), "boundary": sign @ a}

# On an isolated dimer the amplitude is 1/2.
s = 2*cosines(result["amplitude"])

# q is k b/2π, so kd = πq. On an isolated dimer S(k) = (1 - cos kd)/4 for Sᶻ.
q = np.array([q for q, _ in result["intensity"]])
S = np.array([c for _, c in result["intensity"]])
envelope = 4*S / (1 - np.cos(np.pi*q))[:, None]
for l in range(6):
    series[f"dispersion {l}"] = a[l]
    series[f"amplitude {l}"] = s[l]
    # Fourier coefficient, averaged over the Brillouin zone.
    cosine = np.cos(2*np.pi*l*q)
    series[f"intensity {l}"] = (2 if l else 1) * cosine @ envelope / len(q)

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
