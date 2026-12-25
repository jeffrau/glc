"""Compare with Johnson and Wang, Phys. Rev. B 24, 5204 (1981), Tables I to IV, Eqs. (39), (40).

The paper writes, with t = exp(-βD) and K = J(0)/D,
    χ = β Σ_n a_n [βJ(0)]ⁿ,  C = k_B Σ_n b_n [βJ(0)]ⁿ,
    a_n = (1+2t)^-(n+1) Σ a_lm t^m (βD)^-l,  b_n = (βD)² (1+2t)^-(n+2) Σ b_lm t^m (βD)^-l.
The caption of Table I has (βD)^l, but Eq. (36) and the limit D → 0 need (βD)^-l. Tables I and
II have a_lm and b_lm for the fcc lattice. Tables III and IV have them for any lattice, as
c_qlm (see a_n below) and b_qlm, to be multiplied by the lattice sums I_q of Eqs. (A10) to
(A17) and summed over q. All four are in tables.csv, with the coefficients in the order
m = 0, 1, ... in Tables I and III and m = 1, 2, ... in Tables II and IV.

  a, b              model lattice@βD. The coefficients of Kⁿ in Dχ and C/k_B, Tables I and II.
  ax, bx            The same from Tables III and IV.
  chin_p, heatn_p   The coefficients of (8βJ)ⁿ (βD)^(p-n) in χ/β and C/k_B, Tables I and II.
  zero              The coefficients of Kⁿ in Dχ/2 at zero temperature, Eqs. (39) and (40).
                    Eq. (39) has 326383/72 at n = 4. Table I gives 326383/1728 in this limit.

Table IV has -752 for n = 4, q = 1, l = 0, m = 5, next to entries with a denominator of 3. It
disagrees with Table II there, and with every calculated b_4. With -752/3 all of them agree.

The calculated a_4 disagrees too, but only on the fcc and triangular lattices, the two with
triangles. This points to the entries of Table III with n = 4 and q = 2, the only ones that
multiply a sum over triangles at this order. Table I and Eqs. (39) and (40) have the same error.
"""
import csv
import json
from fractions import Fraction
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))
with open("tables.csv") as f:
    tables = list(csv.DictReader(f))

# The number of neighbours z, and of closed walks of three and four steps.
walks = {"chain": (2, 0, 6), "square": (4, 0, 36), "tr": (6, 12, 90),
         "sc": (6, 0, 90), "bcc": (8, 0, 216), "fcc": (12, 48, 540)}

def lattice_sum(lattice, n, q):
    """I_q for order n, Eqs. (A10) to (A17), for nearest-neighbour exchange."""
    z, w3, w4 = walks[lattice]
    return {(0, 1): 1, (2, 1): 1/z, (3, 1): w3/z**3, (3, 2): 1/z**2,
            (4, 1): w4/z**4, (4, 2): w3/z**4, (4, 3): 1/z**3, (4, 4): 1/z**2}[n, q]

def table_sum(table, n, x, lattice="fcc"):
    """The sum over q, l and m at βD = x."""
    total = 0
    for row in tables:
        if row["table"] == table and int(row["n"]) == n:
            weight = lattice_sum(lattice, n, int(row["q"])) if row["q"] else 1/int(row["d"])
            m = 0 if table in ("I", "III") else 1
            for coefficient in row["coefficients"].split():
                total = total + weight*float(Fraction(coefficient))*np.exp(-m*x)/x**int(row["l"])
                m += 1
    return total

def a_fcc(n, x):
    return table_sum("I", n, x) / (1 + 2*np.exp(-x))**(n + 1)

def a_any(n, x, lattice):
    """Eqs. (A3) to (A8)."""
    c0, _, c2, c3, c4 = [table_sum("III", k, x, lattice) / (1 + 2*np.exp(-x))**(k + 1)
                         for k in range(5)]
    return [c0, 2*c0**2, 4*c0**3 + c2, 8*c0**4 + 4*c0*c2 + c3,
            16*c0**5 + 12*c0**2*c2 + 4*c0*c3 + c4][n]

def b(table, n, x, lattice="fcc"):
    return x**2 * table_sum(table, n, x, lattice) / (1 + 2*np.exp(-x))**(n + 2)

# Fixed temperature. The coefficients of (zJ)ⁿ in χ and C with D = 1. A least-squares polynomial
# two degrees below the one through all the points is less sensitive to rounding errors.
chi_J, C_J = {}, {}
for lattice, data in result["fixed temperature"].items():
    for x, chi, C in zip(result["beta"], np.transpose(data["chi"]), np.transpose(data["C"])):
        for series, values in [(chi_J, chi), (C_J, C)]:
            fit = Chebyshev.fit(data["zJ"], values, len(values) - 3)
            series[f"{lattice}@{x}"] = fit.convert(kind=Polynomial).coef

# Double series. The coefficient of βᵖ at the seven values of j = 8J fixes a polynomial in j.
double = result["double series"]
to_powers = np.linalg.inv(np.vander(double["j"], increasing=True))
chi_double = to_powers @ np.array(double["chi"])[:, 1:]  # χ/β. Row n is jⁿ, column p is βᵖ.
E_double = to_powers @ np.array(double["energy"])

# The powers of βD in a_n and b_n follow from Cauchy's integral over a circle around βD = 0.
circle = 1.5*np.exp(2j*np.pi*np.arange(64)/64)

largest = 0
for row in reference:
    model, name, n = row["model"], row["observable"], int(row["power"])
    if name == "zero":
        calculated = result["zero temperature"][model][n]/2
        published = float(Fraction(row["source"]))
    elif "@" in model:
        lattice, x = model.split("@")
        x = float(x)
        # With D = 1 the factors β[βJ(0)]ⁿ and [βJ(0)]ⁿ give powers of x.
        if name in ("a", "ax"):
            calculated = chi_J[model][n]
            published = x**(n+1) * (a_fcc(n, x) if name == "a" else a_any(n, x, lattice))
        else:
            calculated = C_J[model][n]
            published = x**n * b("II" if name == "b" else "IV", n, x, lattice)
    else:
        n, p = map(int, name.removeprefix("chi").removeprefix("heat").split("_"))
        if name.startswith("chi"):
            calculated, function = chi_double[n, p], a_fcc(n, circle)
        else:  # C = -β² dE/dβ
            calculated, function = -(p-1)*E_double[n, p-1], b("II", n, circle)
        # J(0) = 12J is 3j/2.
        published = (3/2)**n * np.mean(function/circle**(p-n)).real

    residual = calculated - published
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

    if name == "bx" and n == 4:
        # The same with -752/3 instead of -752 for q = 1, l = 0, m = 5.
        change = 2/3*752 * lattice_sum(lattice, 4, 1) * x**6 * np.exp(-5*x)/(1 + 2*np.exp(-x))**6
        largest = max(largest, abs(residual - change))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("largest difference in bx at n = 4 with -752/3 in Table IV:", largest)
