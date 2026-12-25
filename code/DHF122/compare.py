"""Compare with Tsirlin et al., Phys. Rev. B 82, 144426 (2010), Sec. VI.

The paper prints the two triplet bands as A_k ± |B_k| through second order. The reference
values are the coefficients, at J4 = 1, of 1, cos k and cos 2k in A_k ("A0", "A1", "A2") and of
the term without a phase in B_k ("B"). "j", "k" and "p" stand for J1, J2 and J2', so "kp" is
the product J2 J2'.

The paper prints (J2 - J2')²/(8 J4) cos k in A_k. GLC gives twice as much, so the three
coefficients of cos k that come from this square disagree. At J1 = 0 the model is two separate
two-leg ladders with legs J2 and J2'. Eq. (94) of Joshi et al., Phys. Rev. B 91, 094404 (2015),
gives their triplet energy with (J2 - J2')²/(4 J4) cos k, as GLC does.
"""
import csv
import json
import math
from fractions import Fraction
from itertools import combinations_with_replacement
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Rungs moved, and the number of equal hops that make up the printed term. The cell holds two
# rungs, so A_k has the moves by 0, 2 and 4 rungs. B_k starts with the move by one rung.
moves = {"A0": (0, 1), "A1": (2, 2), "A2": (4, 2), "B": (1, 1)}

for row in reference:
    rungs, copies = moves[row["model"]]
    n = int(row["power"])
    products = list(combinations_with_replacement("jkp", n))
    matrix = [[math.prod(run[x] for x in product) for product in products] for run in result]
    amplitude = [copies*dict(run["hopping"]).get(rungs, [0, 0, 0])[n] for run in result]
    c = np.linalg.lstsq(matrix, amplitude)[0]
    calculated = c[["".join(product) or "unit" for product in products].index(row["observable"])]
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
