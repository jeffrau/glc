"""Compare with Zheng et al., Phys. Rev. B 74, 224420 (2006), Tables I and II.

  energy      energy per spin E0/N, Table I
  observable  sublattice magnetization M, Table I
  c_m_n       magnon dispersion, Table II, defined by Eq. (9). Each c multiplies the
              average of three terms, cos(m kx/2) cos(n √3 ky/2) and its rotations by
              ±60°. The average is 1 at k = 0, so c is the sum of the hopping amplitudes
              over the displacement (m/2, n√3/2) and all those equivalent to it.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = {}
for t in [0, 1]:
    name = f"triangular_t{t}"
    energy = np.array(result[name]["energy"])
    # The paper's field term is -t (1 - λ) (Sᶻ - 1/2). GLC leaves out the constant.
    energy[:2] += [t/2, -t/2]
    series[name, "energy"] = energy
    series[name, "observable"] = result[name]["M"]

for (u, v), t in result["hopping"]:
    # Displacement u (1/2, √3/2) + v (1/2, -√3/2) and its rotations. The table uses the
    # one closest to the x axis, which has the largest m.
    m, n = max((abs(u + v), abs(u - v)), (abs(2*u - v), abs(v)), (abs(2*v - u), abs(u)))
    key = "triangular_t1", f"c_{m}_{n}"
    series[key] = series.get(key, 0) + np.array(t)

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
