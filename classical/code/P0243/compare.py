"""Compare with Ditzian, J. Phys. C 5, L250 (1972), the series and Table 1 on p. L251.

The paper prints χ/2, with χ = Σ_j <σ_0 σ_j>, as a polynomial in the weights of Eq. (2),
    exp[K(σσ' + SS') + λσσ'SS'] ∝ 1 + y(σσ' + SS') + zσσ'SS'.
In reference.csv, "ashkin2" at power 5 is the coefficient of y³z², and so on. Taking
(SS', σσ') = (1, 1), (-1, -1) and (1, -1) in this equation gives
    4K = ln(1+2y+z) - ln(1-2y+z),  4λ = ln(1+2y+z) + ln(1-2y+z) - 2 ln(1-z).
Table 1 lists the ratios r_n of the coefficients of vⁿ and vⁿ⁻¹ in χ, with v = tanh K and
x = λ/K fixed at -0.2, 0.4, 0.6, 1 and 1.2 ("layer0" to "layer4"). It has r_7 = 2.405 at
x = -0.2, where the printed polynomial itself gives 2.4056.
"""
import csv
import json
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# The coefficient of Kⁿ in χ is a polynomial in x. c[n][j] multiplies xʲKⁿ = Kⁿ⁻ʲλʲ.
x = [int(name) for name in result]
c = [np.polyfit(x, values, n)[::-1] for n, values in enumerate(zip(*result.values()))]

def multiply(a, b):
    """Product of two series, where a[i, j] multiplies yⁱzʲ."""
    product = np.zeros((8, 8))
    for i, j in np.argwhere(a):
        product[i:, j:] += a[i, j] * b[:8-i, :8-j]
    return product

def log(a, b):
    """ln(1 + a y + b z) through seventh order."""
    u = np.zeros((8, 8))
    u[1, 0], u[0, 1] = a, b
    total, power = np.zeros((8, 8)), u
    for n in range(1, 8):
        total += (-1)**(n+1) * power / n
        power = multiply(power, u)
    return total

K = (log(2, 1) - log(-2, 1)) / 4
lam = (log(2, 1) + log(-2, 1) - 2*log(0, -1)) / 4
one = np.zeros((8, 8))
one[0, 0] = 1
K_power, lam_power = [one], [one]
for n in range(7):
    K_power.append(multiply(K_power[-1], K))
    lam_power.append(multiply(lam_power[-1], lam))
half_chi = sum(c[n][j]/2 * multiply(K_power[n-j], lam_power[j])
               for n in range(8) for j in range(n+1))

# χ in powers of v at fixed x, with K = arctanh v = v + v³/3 + v⁵/5 + v⁷/7.
ratio = {}
for i, x in enumerate([-0.2, 0.4, 0.6, 1, 1.2]):
    chi = np.zeros(8)
    power = np.eye(8)[0]
    for n in range(8):
        chi += np.polyval(c[n][::-1], x) * power
        power = np.convolve(power, [0, 1, 0, 1/3, 0, 1/5, 0, 1/7])[:8]
    ratio[f"layer{i}"] = [None, *chi[1:]/chi[:-1]]

for row in reference:
    n = int(row["power"])
    if row["observable"] == "ratio":
        calculated = float(ratio[row["model"]][n])
    else:
        j = int(row["model"].removeprefix("ashkin"))  # the power of z
        calculated = float(half_chi[n-j, j])
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
