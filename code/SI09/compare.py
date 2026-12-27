"""Compare with Wang and Lee, Phys. Rev. Lett. 38, 912 (1977), the coefficients on p. 914.

With t = exp(-βD) and x = βJ the paper writes
    χ = χ₀ Σ_n a_n xⁿ,  χ₀ = β/(1 + t/2),
and gives a_n in terms of C_n = (1 + t/2)^-n Σ_m C_nm (2βD)^-m, with C_nm in closed form.
  chin_p  model lattice,R. The coefficient of (8βJ)ⁿ (βD)^(p-n) in χ/β.
  long    model lattice,R@βD. The coefficient of (zJ/D)ⁿ in Dχ.

The printed C_32 has a term R³z³γ₃ in front of R³z³γ₃ (-4 + 7t + 4t² - 7t³). The second term
vanishes for D → 0, where t = 1, and cancels the double pole (βD)^-2 there. The first term does
not, although χ must stay finite. It is kept here as printed. It contributes only for R ≠ 0 on
the fcc lattice, the only one with triangles.
"""
import csv
from fractions import Fraction
from math import isclose
import json
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# The number of neighbours z and the closed walks of three and four steps, z³γ₃ and z⁴γ₄.
walks = {"sc": (6, 0, 90), "bcc": (8, 0, 216), "fcc": (12, 48, 540)}

def a_n(n, y, lattice, R, isolated):
    """a_n at βD = y, as printed on p. 914. `isolated` multiplies the isolated term of C_32."""
    z, w3, w4 = walks[lattice]
    t = np.exp(-y)
    C2 = [z*(-4 + t) + R**2*z*(-2*t + t**2)/2,
          2*R**2*z*(-1 + t**2)]
    C3 = [z*(16 - 8*t + t**2)/3 + 2*w3*(-4 + t) - 2*R**2*z*t**2 + R**3*w3*(2*t + t**3)/6,
          2*R**2*z*(4 + t - 2*t**2) + R**3*w3*(-6*t + 4*t**2 - t**3),
          2*R**2*z*(-2 - t + 2*t**2 + t**3) + isolated*R**3*w3
          + R**3*w3*(-4 + 7*t + 4*t**2 - 7*t**3)]
    C4 = [z*(-256 + 168*t - 30*t**2 + t**3)/12 + 3*z**2*(32 - 14*t + t**2)/2
          + 2*w3*(16 - 8*t + t**2) + 4*w4*(-4 + t)
          + R**2*(z*(-6*t + 29*t**2 - 2*t**3)/3 + 2*z**2*(24*t - 16*t**2 + t**3)/3
                  + w3*(-6*t - 13*t**2 + t**3)/3)
          - R**3*w3*(18*t + 7*t**2 + 2*t**3)/3
          + R**4*(z*(18*t - 35*t**2 + 32*t**3)/24 + z**2*(-18*t + 35*t**2 - 32*t**3)/12
                  + w4*(10*t + 9*t**2 + 10*t**3 + t**4)/24),
          R**2*(2*z*(-8 + 9*t**2 - t**3) + z**2*(16 - 10*t - 31*t**2 + 4*t**3)
                + 3*w3*(8 + 2*t - 3*t**2))
          + R**3*2*w3*(18*t - t**2 + 4*t**3)
          + R**4*(z*(6*t - 17*t**2 + 8*t**3)/2 + z**2*(12*t + 22*t**2 - 22*t**3 + 3*t**4)/2
                  - w4*(6*t + 7*t**2 - 2*t**3 + t**4)/2),
          R**2*(-4*z*(4 + t**2 + t**3) + 2*z**2*(16 + 6*t - t**2) + 2*w3*(-16 - 6*t + t**2))
          + R**3*w3*(16 - 54*t - 13*t**2 + 34*t**3 - t**4)
          + R**4*(z*(-8 - 34*t + 6*t**2 - 20*t**3 + 5*t**4)
                  + z**2*(8 + 82*t - 117*t**2 + 62*t**3 - 11*t**4)/2
                  - w4*(30*t - 69*t**2 + 38*t**3 - 5*t**4)/2),
          R**2*(4*z*(6 + t - 7*t**2 - t**3 + t**4)
                + 2*z**2*(-16 - 6*t + 17*t**2 + 6*t**3 - t**4)
                + 2*w3*(16 + 6*t - 17*t**2 - 6*t**3 + t**4))
          + R**3*2*w3*(-8 + 10*t + 15*t**2 - 10*t**3 - 7*t**4)
          + R**4*(z*(20 + 54*t - 43*t**2 - 54*t**3 + 23*t**4)
                  + 2*z**2*(4 - 36*t + 22*t**2 + 36*t**3 - 26*t**4)
                  - w4*(12 - 34*t + 13*t**2 + 34*t**3 - 25*t**4))]
    C2, C3, C4 = [sum(C/(2*y)**m for m, C in enumerate(Cn)) / (1 + t/2)**k
                  for k, Cn in [(2, C2), (3, C3), (4, C4)]]
    a1 = 2*z/(1 + t/2)
    return [1, a1, C2 + a1**2, C3 + 2*a1*C2 + a1**3,
            C4 + 2*a1*C3 + 3*a1**2*C2 + a1**4][n]

# Double series. The coefficient of βᵖ at the five values of j = 8J fixes a polynomial in j.
to_powers = np.linalg.inv(np.vander(result["j"], increasing=True))
double = {model: to_powers @ np.array(chi)[:, 1:]  # χ/β. Row n is jⁿ, column p is βᵖ.
          for model, chi in result["double series"].items()}
# The powers of βD in the printed functions follow from Cauchy's integral over a circle around
# βD = 0.
circle = 1.5*np.exp(2j*np.pi*np.arange(64)/64)

# Fixed temperature. The coefficients of (zJ)ⁿ in χ with D = 1, from the polynomial through all
# the points.
fixed = {}
for model, chi in result["fixed temperature"].items():
    for beta, values in zip(result["beta"], np.transpose(chi)):
        fit = Chebyshev.fit(result["zJ"], values, len(values) - 1)
        fixed[f"{model}@{beta}"] = fit.convert(kind=Polynomial).coef

largest = 0
for row in reference:
    model, power = row["model"], int(row["power"])
    lattice, R = model.split("@")[0].split(",")
    R = float(R)
    # The printed value, and the same without the isolated term of C_32.
    if "@" in model:
        n, y, z = power, float(model.split("@")[1]), walks[lattice][0]
        calculated = fixed[model][n]
        published, without = [(y/z)**n * a_n(n, y, lattice, R, isolated) * y/(1 + np.exp(-y)/2)
                              for isolated in (1, 0)]  # (βJ)ⁿ is (zJ/D)ⁿ (βD/z)ⁿ.
    else:
        n, p = map(int, row["observable"].removeprefix("chi").split("_"))
        calculated = double[model][n, p]
        published, without = [
            np.mean(a_n(n, circle, lattice, R, isolated)/(1 + np.exp(-circle)/2)/circle**(p-n)).real
            / 8**n for isolated in (1, 0)]  # (βJ)ⁿ is (8βJ)ⁿ/8ⁿ.

    # Check the tabulation against the formula before using the tabulated value.
    source = float(Fraction(row["source"]))
    if not isclose(published, source, rel_tol=1e-14, abs_tol=2e-13):
        raise ValueError(f"Formula disagrees with source for {row['model']} {row['observable']} at {row['power']}")
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")
    if row["status"] == "mismatch":
        largest = max(largest, abs(calculated - without))

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("largest difference in the others without the isolated term of C_32:", largest)
