"""Compare with Richter et al., J. Phys.: Conf. Ser. 529, 012023 (2014), Figs. 1, 3 and 4.

The figures show Padé approximants [4,6], [5,5] and [6,4], numerator first, of the series for
χ(β) through β¹⁰. χ is per spin in units of g²μ_B²/|J1| and T in units of |J1|.
    curve        χ against x = T/S(S+1), Fig. 1(c) and (d), from the [6,4] approximant
    temperature  position of the maximum of χ, T_max/S(S+1), against x = J2, Figs. 3 and 4
    height       χ at the maximum, against x = J2, Figs. 3 and 4
The published points are read from the vector graphics of the figures.

Two temperatures in Fig. 4(b) disagree, [4,6] and [6,4] at S = 1/2, J1 = -1 and J2 = 1.5. The
markers for [4,6], [5,5] and [6,4] there are at T = 1.29, 1.30 and 1.31. These are the calculated
1.2927, 1.2983 and 1.3136 rounded to 0.01. The other published temperatures all lie within 0.0003
of multiples of 0.001. So the maxima were probably sought in steps of 0.001, and here of 0.01.
"""
import csv
import json
from functools import cache
from numpy.polynomial import Polynomial
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

T_chi = {(run["S"], run["J1"], run["J2"]): run["T chi"] for run in result}

@cache
def approximant(S, J1, J2, m):
    return glc.pade([0] + T_chi[S, J1, J2], m, 10 - m)  # χ = β Tχ

@cache
def maximum(S, J1, J2, m):
    """β and χ at the highest maximum of the Padé approximant P/Q."""
    chi = approximant(S, J1, J2, m)
    P, Q = Polynomial(chi.numerator), Polynomial(chi.denominator)
    slope = P.deriv()*Q - P*Q.deriv()  # The slope of P/Q, times Q².
    maxima = [b.real for b in slope.roots()
              if abs(b.imag) < 1e-7 and b.real > 0 and slope.deriv()(b.real) < 0]
    # Some approximants have a pole almost cancelled by a zero, with a lower maximum beside it.
    beta = max(maxima, key=chi.evaluate)
    return beta, chi.evaluate(beta)

for row in reference:
    S = float(row["spin"])
    fit = S, float(row["j1"]), float(row["j2"]), int(row["numerator"])
    if row["kind"] == "curve":
        T = float(row["x"]) * S*(S+1)
        calculated = approximant(*fit).evaluate(1/T)
    elif row["kind"] == "temperature":
        calculated = 1/(maximum(*fit)[0] * S*(S+1))
    else:
        calculated = maximum(*fit)[1]

    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
