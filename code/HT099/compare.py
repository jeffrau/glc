"""Compare with Dalton, Proc. Phys. Soc. 88, 659 (1966), Appendices 1-5.

With K_r = J_r/(2 S² kT) and X = S(S+1), per spin,
    log Z = log(2S+1) + Σ e_rs K1ʳ K2ˢ,   kT χ/m² = (X/3S²) (1 + Σ b_rs K1ʳ K2ˢ).
Appendices 1-4 give e_rs and b_rs for any lattice in terms of X and the lattice constants of
Appendix 5. reference.csv has their values at spin 1/2. There logZ_s is e_rs and Tchi_s is b_rs,
and the power is r + s.

The five differences are all in e_42 of the Heisenberg model. In the bracket after [T_2], p. 670
has two terms in X³, -2016 X³ and -4788 X³. The second should be -4788 X², and then all five
agree. The paper's e_60 shows this too. For K1 = K2 a triangle does not depend on which bonds are
which, so the brackets after [T_2] in e_51, e_42, e_33 and e_24 must add up to the one after [T_1]
in e_60. They do so only with X².
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def polynomial(points):
    """Coefficients of the polynomial through the points (x, y), lowest power first."""
    total = [0]*len(points)
    for xi, yi in points:
        term = [yi]
        for xj, _ in points:
            if xj != xi:  # Multiply by (x - xj)/(xi - xj).
                term = [(a - xj*b)/(xi - xj) for a, b in zip([0] + term, term + [0])]
        total = [t + c for t, c in zip(total, term)]
    return total

coefficients = {}
for model, runs in result.items():
    for n in range(1, 7):
        log_Z, chi = [], []
        for run in runs:
            # The order-n term divided by K1ⁿ is a polynomial in K2/K1.
            ratio, scale = Fraction(run["K2"], run["K1"]), run["K1"]**n
            log_Z.append((ratio, Fraction(run["log Z"][n])/scale))
            # χ of Sᶻ starts with the Curie law 1/(4kT). Its moment is m Sᶻ/S = 2m Sᶻ, so
            # kT χ/m² is 4 times the coefficient n + 1.
            if n < 6:
                chi.append((ratio, 4*Fraction(run["chi"][n+1])/scale))
        coefficients[model, "logZ", n] = polynomial(log_Z)
        coefficients[model, "Tchi", n] = polynomial(chi)

for row in reference:
    name, s = row["observable"].split("_")
    calculated = coefficients[row["model"], name, int(row["power"])][int(s)]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
