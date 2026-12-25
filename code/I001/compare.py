"""Compare with Singh and Gelfand, Phys. Rev. B 52, R15695 (1995).

  4*t(x,y)  Table I. The dispersion is ε(q) = Σ_r t(r) exp(iq·r). The table gives four
            times the sum of t over (x,y) and the displacements equivalent to it.
  A(x,y)    Table II, the same sum for the one-magnon weight A(q), without the four.
  gap       C in ε(q) = C + D q² + ..., Eq. (2)
  B         squared spin-wave velocity 2CD, Eq. (3). Rows pade_m_n evaluate the
            [m/n] Padé approximant in α² at α = 1, and velocity is its square root.
"""
import csv
import json
from collections import defaultdict
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

series = defaultdict(lambda: np.zeros(11))
C, D = np.zeros(11), np.zeros(11)
for (x, y), t in result["hopping"]:
    t = np.array(t)
    series["square", f"4*t({max(abs(x), abs(y))},{min(abs(x), abs(y))})"] += 4*t
    C += t
    D -= x**2 * t / 2  # q along x
B = 2*np.convolve(C, D)[:11]
series["Gamma", "gap"] = C
series["Gamma", "B"] = B

# The paper sums the weights of Sˣ and Sʸ, which are equal.
A = 2*np.fft.ifft2(np.reshape(result["weight"], (20, 20, 10)), axes=(0, 1)).real
for x in range(-9, 10):
    for y in range(-9, 10):
        r = f"A({max(abs(x), abs(y))},{min(abs(x), abs(y))})"
        series["square", r][:10] += A[x, y]

for row in reference:
    if row["model"].startswith("pade"):
        _, m, n = row["model"].split("_")
        calculated = glc.pade(B[::2][:int(m)+int(n)+1], int(m), int(n)).evaluate(1)
        if row["observable"] == "velocity":
            calculated **= 0.5
    else:
        calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
