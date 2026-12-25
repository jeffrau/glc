"""Compare with Parrinello and Arai, Phys. Rev. B 10, 265 (1974), Tables I to III, at γ = 0.

The tables give three quantities divided by their values in the Néel state:
    the energy E, the staggered moment ξ and the nearest-neighbour correlation η = <Sᶻ_a Sᶻ_b>.
With x = 1 - γ the energy is E = 1 + C_1 x² + C_2 x⁴ + C_3 x⁶, Eq. (6.1). The rows of the tables are
    E_0(4), E_0(6)   the series through x⁴ or x⁶,
    E_∞(4)           1 + C_1 x² / [1 - (C_2/C_1) x²], Eq. (6.4),
    E_∞(6)           1 + C_1 x² / {1 - (C_2/C_1) x² - [C_3/C_1 - (C_2/C_1)²] x⁴}, Eq. (6.7).
In E_∞ some diagrams are repeated to infinite order. For ξ and η the paper differentiates E
with respect to ε, which acts as a staggered field, Eq. (6.10), and to γ, Eq. (6.11).

"power" is 4 or 6, and "observable" is
    E, xi, eta               from E_0. Here η is the ratio to the Néel value, which Table III
                             follows. Eqs. (6.9) and (6.11) as printed have another factor and sign.
    sum_E, sum_xi, sum_eta   from E_∞
    1000_delta               10³ times the last term of E_0
    sum_delta                10³ (E_∞ - E_0)
Table I heads the last two 10³ ΔE, and they are compared like that. Its numbers are 10⁴ ΔE: the
spin-1/2 chain goes from 2 to 1.7500 and the table has -2500. So these rows disagree unless zero.

Nearly all other differences arise because the paper sums coefficients given to four decimals.
Three entries of Table III are further off: 0.6000 for E_∞(4) of the spin-1/2 chain, 0.8863 for
E_∞(6) of spin 1 on the simple cubic lattice and 0.9675 for E_0(4) of spin 5/2 on the bcc lattice.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def infinite(C, n):
    """E_∞(n) at x = 1, Eq. (6.4) or (6.7)."""
    r = C[1]/C[0]
    return 1 + C[0]/(1 - r - (C[2]/C[0] - r**2 if n == 6 else 0))

values = {}
for model, series in result.items():
    # Orders 0 to 6 relative to the Néel state. Odd orders vanish.
    E, xi, eta = (np.array(series[name])/series[name][0] for name in ("energy", "moment", "bond"))
    for n in (4, 6):
        values[model, "E", n] = E[:n+1].sum()
        values[model, "xi", n] = xi[:n+1].sum()
        values[model, "eta", n] = eta[:n+1].sum()
        values[model, "1000_delta", n] = 1000*E[n]

        # A small staggered field h changes C_i by h times the x²ⁱ term of ξ, and a small extra
        # Sᶻ_a Sᶻ_b exchange changes it by h times that of η. The derivative is taken with
        # imaginary h, f'(0) = Im f(ih)/h.
        C, h = E[2:7:2], 1e-20
        values[model, "sum_E", n] = infinite(C, n)
        values[model, "sum_xi", n] = 1 + infinite(C + 1j*h*xi[2:7:2], n).imag/h
        values[model, "sum_eta", n] = 1 + infinite(C + 1j*h*eta[2:7:2], n).imag/h
        values[model, "sum_delta", n] = 1000*(infinite(C, n) - E[:n+1].sum())

for row in reference:
    calculated = float(values[row["model"], row["observable"], int(row["power"])])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
