"""Compare with Ghioldi et al., Phys. Rev. B 91, 134423 (2015), Table I, column "Series".

The table has estimates of the moment m at λ = 1, with error bars. The authors change variables to
remove a square-root singularity at λ = 1 and then use Dlog Padé approximants. They do not print
the new variable. Here it is the usual δ = 1 - √(1 - λ), and
    m = m(0) exp ∫₀¹ [L/M] dδ,   [L/M] ≈ (dm/dδ)/m,
with the three choices [4/6], [5/5] and [6/4] that use all eleven orders. One with a pole on the
path is left out. The value compared is the median of the others.

The paper does not say which approximants it kept, how it averaged them or how large its
ordering field was. So nothing is graded. The reference file has the error bars as tolerances.
"""
import csv
import json
import math
from statistics import median
import numpy as np
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

nodes, weights = np.polynomial.legendre.leggauss(200)
path = (nodes + 1)/2

def estimate(moment, L, M):
    fit = moment.dlog_pade(L, M)
    if any(abs(pole.imag) < 1e-10 and 0 <= pole.real <= 1 for pole in fit.poles):
        return None
    integral = weights @ [fit.evaluate(delta) for delta in path] / 2
    return moment.coefficients[0]*math.exp(integral)

for row in reference:
    alpha = row["model"].split("_")[1]
    # λ = 2δ - δ²
    moment = glc.Series(result[alpha]).compose(glc.Series([0, 2, -1] + [0]*9))
    estimates = {f"dlog{L}{M}": estimate(moment, L, M) for L, M in [(4, 6), (5, 5), (6, 4)]}
    calculated = median(value for value in estimates.values() if value is not None)
    row.update(estimates, actual=calculated, residual=calculated - float(row["source"]),
               status="ungraded")
    print(f"α = {alpha}: {calculated:.4f}, paper {row['source']} ± {row['tolerance']}")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
