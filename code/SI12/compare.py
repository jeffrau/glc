"""Compare with Papanicolaou and Spathis, Phys. Rev. B 52, 16001 (1995).

The paper prints the coefficients of (1/α)ⁿ, α = A/J, in closed form. Energies are in units
of A, with τ = T/A and β = 1/τ. In reference.csv, `power` is n. By observable, with the model:
  energy              ε      ground-state energy per spin, Eq. (2.16)
  doublet_l           0      coefficient of cos(lk) in the exciton energy, Eq. (2.18)
  minus_l, plus_l     ε      the same for the branches ω₋ and ω₊
  zero                0      susceptibility to a field in the plane at T = 0, Eq. (4.32)
  high                aα     coefficient of βⁿ in the specific heat, Eq. (3.23)
  free, heat          ε@τ    free energy, Eqs. (3.18) and (3.19), and specific heat, Eq. (3.20)
  x, y, z             ε@τ    susceptibilities χ₁, χ₂ and χ₃, Eqs. (4.21), (4.24), (4.26), (A2)
  sumheat             ε@α    specific heat summed through 1/α³ at τ = x (Figs. 1 to 4)
  sumx, sumz          ε@α    χ₁ and χ₃ summed through 1/α² at τ = x (Fig. 5)
"""
import csv
from fractions import Fraction
from math import isclose
import json
from math import exp
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def ground_energy(n, eps):  # Eq. (2.16)
    return [0, 0, -1/(1 - eps**2), 1/(2*(1 - eps**2))][n]

def exciton(n, k, s):  # Eq. (2.18), with s = ε for ω₊ and -ε for ω₋
    return [1 + s + 0*k,
            -2*np.cos(k),
            1/(1 - s) + (1 - np.cos(2*k))/(1 + s),
            np.cos(k)/(2*(1 - s)**2) - (1 - np.cos(2*k))/(1 - s**2)
            + (np.cos(k) - np.cos(3*k))/(1 + s)**2][n]

def free_energy(n, eps, tau):
    b = 1/tau
    u = np.exp(-b)
    if eps == 0:  # Eq. (3.19)
        return [-np.log(1 + 2*u)/b, 0*u, -(1 + u)*(1 + (2*b - 1)*u)/(1 + 2*u)**2,
                (1 - (2*b + 1)*u**2)/(2*(1 + 2*u)**2)][n]
    # Eq. (3.18)
    z0 = 1 + 2*u*np.cosh(eps*b)
    sh, ch = np.sinh(2*eps*b), np.cosh(2*eps*b)
    return [-np.log(z0)/b, 0*u,
            -(b*u**2 + 2*b*u*np.cosh(eps*b) + u**2*sh/(2*eps)
              + (1 - u**2*(ch + eps*sh))/(1 - eps**2))/z0**2,
            (1 - u**2*ch - 2*u**2*sh/(2*eps))/(2*(1 - eps**2)*z0**2)][n]

def specific_heat(n, eps, tau):
    """C = -τ ∂²f/∂τ², Eq. (3.20). The derivative is Cauchy's integral over a circle around τ."""
    phase = np.exp(2j*np.pi*np.arange(64)/64)
    r = tau/2
    return -tau * 2*np.mean(free_energy(n, eps, tau + r*phase)/phase**2).real/r**2

def susceptibility(n, axis, eps, tau):
    b, u = 1/tau, exp(-1/tau)
    if eps == 0 and axis in "xy":  # Eq. (4.24)
        chi0 = 2*(1 - u)/(1 + 2*u)
        return [chi0, 2*chi0**2,
                (17 - (6*b**2 + 4*b + 30)*u - (34*b - 63)*u**2 - (16*b + 50)*u**3)/(1 + 2*u)**3][n]
    if eps == 0:  # Eq. (4.26)
        chi0 = 2*b*u/(1 + 2*u)
        return [chi0, 2*chi0**2, 2*b**2*u*((b - 2) + (8*b + 2)*u**2)/(1 + 2*u)**3][n]
    # Eqs. (4.21) and (A2), with the energies ε₁, ε₂, ε₃ permuted for each axis.
    e1, e2, e3 = {"x": (1 - eps, 1 + eps, 0), "y": (1 + eps, 0, 1 - eps),
                  "z": (0, 1 - eps, 1 + eps)}[axis]
    w1, w2, w3 = exp(-b*e1), exp(-b*e2), exp(-b*e3)
    z0 = w1 + w2 + w3
    f = (w2 - w3)/(e2 - e3)
    d12, d13, d23 = [(p**2 - q**2)/(e - g) for p, q, e, g in
                     [(w1, w2, e1, e2), (w1, w3, e1, e3), (w2, w3, e2, e3)]]
    chi0 = -2*f/z0
    return [chi0, 2*chi0**2,
            -16*(f/z0)**3 - 2*b**2*f/z0**3*(w1**2 + w2**2 + w3**2 + (d12 + d13 + d23)/b)
            + (2*b**2*d23 + 2*b*(w2**2 + w3**2 - 8*w2*w3)/(e2 - e3)**2
               - (2*b*w2**2 + d12)/((e1 - e2)*(e2 - e3)) + (2*b*w3**2 + d13)/((e1 - e3)*(e2 - e3))
               + 4*(d12 + d13)/(e2 - e3)**2 - 6*d23/(e2 - e3)**2
               - 16*(w1**2 - w2*w3)/((e2 - e3)**2*(2*e1 - e2 - e3)))/z0**2][n]

def harmonic(l, k, values):
    """Coefficient of cos(lk)."""
    return np.mean(np.cos(l*k)*values) * (1 if l == 0 else 2)

# The calculated coefficients of Jⁿ at each temperature, from the polynomial in J through all
# the points.
thermal = {}
for eps, data in result["thermal"].items():
    for i, tau in enumerate(result["T"]):
        for quantity, values in data.items():
            fit = Chebyshev.fit(result["J"], np.array(values)[:, i], len(values) - 1)
            thermal[eps, tau, quantity] = fit.convert(kind=Polynomial).coef[:4]
        thermal[eps, tau, "free"] = -tau*thermal[eps, tau, "log Z"]

k = 2*np.pi*np.array(result["momenta"])[:, 0]
for row in reference:
    name, n = row["observable"], int(row["power"])
    if name == "zero":
        calculated, published = result["response"][n], [2, 8, 17, 29][n]
    elif name == "high":
        alpha = float(row["model"][1:])
        calculated = -(n-1)*result["high temperature"][row["model"][1:]][n-1]  # C = -β² dE/dβ
        published = {2: 2/9 + 4/(3*alpha**2), 3: 2/27 - 2/(3*alpha**3)}[n]
    elif name == "energy":
        calculated = result["ground state"][row["model"]]["energy"][n]
        published = ground_energy(n, float(row["model"]))
    elif "_" in name:
        branch, l = name.split("_")
        bands = result["ground state"][row["model"]]["bands"]
        energies = np.array([band[-1 if branch == "plus" else 0][n] for band in bands])
        s = float(row["model"]) * (1 if branch == "plus" else -1)
        calculated = harmonic(int(l), k, energies)
        published = harmonic(int(l), k, exciton(n, k, s))
    else:
        eps, parameter = row["model"].split("@")
        quantity = name.removeprefix("sum")
        if name.startswith("sum"):  # through order n
            alpha, tau, orders = float(parameter), float(row["x"]), range(n + 1)
        else:  # order n alone
            alpha, tau, orders = 1, float(parameter), [n]
        calculated = published = 0
        for m in orders:
            calculated += thermal[eps, tau, quantity][m] / alpha**m
            if quantity == "free":
                term = free_energy(m, float(eps), tau)
            elif quantity == "heat":
                term = specific_heat(m, float(eps), tau)
            else:
                term = susceptibility(m, quantity, float(eps), tau)
            published += term / alpha**m

    # Check the tabulation against the formula before using the tabulated value.
    source = float(Fraction(row["source"]))
    if not isclose(published, source, rel_tol=1e-14, abs_tol=2e-13):
        raise ValueError(f"Formula disagrees with source for {row['model']} {row['observable']} at {row['power']}")
    residual = calculated - source
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
