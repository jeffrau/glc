"""Compare with Tang, Iyer and Rigol, Phys. Rev. B 91, 161109(R) (2015), at l = 14 sites.

  profile   Fig. 2, black circles, momentum distribution of the initial state at T_I = 2,
            m_k = Σ_r e^{ikr} <b†_0 b_r> with <b†_0 b_r> = 2 <Sˣ_0 Sˣ_r>, against x = k/π
  energy    Fig. 5(a), Δ(E)_13 = |E_13 - E_14|/|E_14|, Eq. (5), in the diagonal ensemble (DE)
            at h = 0.6, against x = T_I
The tolerance is the size of the marker.

83 of the 100 circles in Fig. 2 disagree. The circles obey m_k + m_{π-k} = 1, so <b†_0 b_r> has
to vanish at every even distance r ≠ 0. This holds for fermions at half filling but not for
hard-core bosons, for which GLC gives <b†_0 b_2> = 0.008.
"""
import csv
import json
from math import cos, pi

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    x = float(row["x"])
    if row["observable"] == "profile":
        # r and -r contribute equally.
        correlation = [2*c for c in result["correlation"]]
        calculated = correlation[0] + 2*sum(correlation[r]*cos(pi*x*r) for r in range(1, 14))
    else:
        at = result["T_I"].index(x)
        E_13, E_14 = result["energy"]["13"][at], result["energy"]["14"][at]
        calculated = abs(E_13 - E_14)/abs(E_14)
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
