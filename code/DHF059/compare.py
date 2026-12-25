"""Estimate the critical coupling of Matsushita, Gelfand and Ishii, J. Phys. Soc. Jpn. 66, 3648 (1997).

At θ = 0 the paper finds antiferromagnetic order above λ_c ≈ 0.71 (page 14 of the preprint), from
biased differential approximants to the susceptibility and the gap. Here a series f(λ) is
continued by the solution of
    P(λ) f + Q(λ) f' = R(λ),
where P, Q and R are polynomials of degrees p, q and r. Where Q(λ_c) = 0,
    f ~ (λ_c - λ)^x,  x = -P(λ_c)/Q'(λ_c),
and the bias sets x to the exponent the paper expects, -γ = -1.4 for chi and ν = 0.71 for gap.

The paper puts the uncertainty of its critical couplings at about 0.002 (page 8), but does not list
its approximants. The degrees below are our choice, and all are shown. The estimates are therefore
not graded. In the table 232 stands for p = 2, q = 3 and r = 2, and 35– for p = 3, q = 5 and R = 0.
"""
import csv
import json
import numpy as np
from numpy.polynomial import Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    published = float(next(csv.DictReader(f))["source"])

# Degrees p, q and r. With r = -1, R vanishes.
degrees = [(2, 3, 2), (3, 2, 2), (2, 2, 3), (3, 5, -1), (4, 4, -1), (5, 3, -1)]

rows = []
for name, exponent in [("chi", -1.4), ("gap", 0.71)]:
    f = Polynomial(result[name])
    order = f.degree() - 1  # f' is known through λ⁷
    for p, q, r in degrees:
        # The powers r + 1 to 7 of P f + Q f' must vanish. That leaves two independent
        # solutions, P1, Q1 and P2, Q2.
        terms = [f*Polynomial.basis(i) for i in range(p + 1)]
        terms += [f.deriv()*Polynomial.basis(i) for i in range(q + 1)]
        equations = np.array([t.coef[r+1:order+1] for t in terms]).T
        solutions = np.linalg.svd(equations)[2][-2:]
        (P1, Q1), (P2, Q2) = [(Polynomial(s[:p+1]), Polynomial(s[p+1:])) for s in solutions]

        # Some combination of the two has Q = 0 and P + x Q' = 0 at λ_c if this vanishes there.
        condition = (P1 + exponent*Q1.deriv())*Q2 - (P2 + exponent*Q2.deriv())*Q1
        root = None
        for z in condition.roots():
            if abs(z.imag) > 1e-9 or z.real <= 0:
                continue
            z = z.real
            Q = Q2(z)*Q1 - Q1(z)*Q2
            # λ_c must be a simple zero of Q, with no other between it and λ = 0.
            zeros = Q.roots()
            zeros = zeros[abs(zeros.imag) < 1e-6].real
            if np.sum((zeros > 0) & (zeros < z + 1e-6)) == 1:
                root = z
        label = f"{p}{q}{r}" if r >= 0 else f"{p}{q}–"
        rows.append([name, exponent, label, published, root, None if root is None else root - published])
        print(name, label, "none" if root is None else f"{root:.5f}")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["channel", "bias", "degrees", "paper", "root", "difference"])
    writer.writerows(rows)
