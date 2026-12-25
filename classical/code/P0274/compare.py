"""Compare with Okamoto, Oguchi and Ueno, Prog. Theor. Phys. 67, 689 (1982), Eqs. (3) and (4).

Both equations are series in x = tanh(J_A/2kT) for
    χ/χ₀ = 1 + (1/N) Σ_(i≠j) [<σ_i σ_j>],
where [ ] is the average over the disorder. Eq. (3) is the site model, Eq. (4) the bond model.
reference.csv has their coefficients worked out at c_A = 1/4, 1/2 and 3/4, with the numbers of
walks c_n from Fisher and Gaunt, Phys. Rev. 133, A224 (1964), Table IV. For example, site3d2
is the site model at c_A = 3/4 in two dimensions.

The x⁹ term of Eq. (3) disagrees in two dimensions. Inside its last bracket the terms with
L_9,11 and with f(1)(L_9,5 - L_9,16 F_2) have the opposite sign to the same terms of Eq. (4).
The two equations must agree at c_A = 1, and at x⁹ in three dimensions they do so only with
these two signs reversed. That also removes the three mismatches here.

From boxes to the lattice. Let C_ij = [<σ_i σ_j>]. If two parts of a graph share only the site
v, then C_ij = C_iv C_vj for i and j on either side of v, since their bonds are independent.
The matrix C⁻¹ - 1 of the graph is then the sum of those of its parts, and 1/χ is 1 plus a sum
over graphs without such a cut site. Apart from a single bond, those that fill a box with sides
L₁, L₂, ... have at least 2 Σ_a (L_a - 1) bonds, each with a power of x, so a few small boxes are
enough.

In the site model the two parts also share the atom at v. There C has rows and columns for a
site together with its kind of atom. C_ia,jb is the average of <σ_i σ_j> with kind b at j,
given kind a at i.
"""
import csv
import json
from fractions import Fraction
from itertools import permutations, product
from math import prod
import numpy as np

with open("result.json") as f:
    boxes = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# K_power[n] is Kⁿ as a series in x, from K = atanh x = x + x³/3 + x⁵/5 + ...
atanh = [1/n if n % 2 else 0 for n in range(10)]
K_power = [np.eye(10)[0]]
for n in range(1, 10):
    K_power.append(np.convolve(K_power[-1], atanh)[:10])
K_power = np.array(K_power)

def average(box, law, c_A):
    """The matrix C as a power series in x."""
    bonds, order = box["bonds"], len(box["runs"][0]["correlations"])
    sites = 1 + max(j for i, j in bonds)
    pairs = np.triu_indices(sites, 1)

    # <σ_i σ_j> for each choice of the signs in reproduce.py. It is a ratio of polynomials in x
    # with integer coefficients and a denominator 1 + ..., so its series has integer coefficients.
    correlations = {}
    for run in box["runs"]:
        c = np.zeros((order, sites, sites), dtype=int)
        c[(slice(None), *pairs)] = (K_power[:order, :order].T @ run["correlations"]).round()
        correlations[tuple(run["signs"])] = c + c.transpose(0, 2, 1)
        correlations[tuple(run["signs"])][0] += np.eye(sites, dtype=int)

    # A choice has 0 for an A atom or positive bond and 1 for a B atom or negative bond.
    kinds, choices = (2, sites) if law == "site" else (1, len(bonds))
    C = np.zeros((order, kinds*sites, kinds*sites), dtype=int)
    for choice in product([0, 1], repeat=choices):
        if law == "site":
            signs = [-1 if choice[i] and choice[j] else 1 for i, j in bonds]
            rows = [2*i + kind for i, kind in enumerate(choice)]
        else:
            signs = [-1 if negative else 1 for negative in choice]
            rows = list(range(sites))
        # Reverse spins to make the first bond to each site positive, as in reproduce.py.
        flip = [1] + [0]*(sites - 1)
        for (i, j), sign in zip(bonds, signs):
            flip[j] = flip[j] or flip[i]*sign
        fixed = tuple(flip[i]*flip[j]*sign for (i, j), sign in zip(bonds, signs))
        # The probability of the choice, times 4 for each atom or bond.
        weight = prod(int(4*(1 - c_A)) if c else int(4*c_A) for c in choice)
        C[:, np.array(rows)[:, None], rows] += weight*np.outer(flip, flip)*correlations[fixed]

    C = C*Fraction(1, 4**choices)
    if law == "site":  # Divide by the probability of the atom at i.
        C[:, 0::2] /= c_A
        C[:, 1::2] /= 1 - c_A
    return C

def inverse(series):
    """Inverse of a power series of matrices that starts with 1."""
    out = [series[0]]
    for n in range(1, len(series)):
        out.append(-sum(series[m] @ out[n-m] for m in range(1, n + 1)))
    return np.array(out)

def orientations(box, d):
    """The distinct ways to place a box along the axes in d dimensions, as lists of sides."""
    return set(permutations([int(side) for side in box.ljust(d, "1")]))

chi = {}
for law, quarter in product(["site", "bond"], [1, 2, 3]):
    c_A = Fraction(quarter, 4)
    kinds = 2 if law == "site" else 1
    weights = {}
    for name, box in boxes.items():
        # Σ_ij (C⁻¹ - 1)_ij for the box, less the weights of the smaller boxes inside it.
        total = inverse(average(box, law, c_A))
        sites = total.shape[1]//kinds
        total = total.reshape(-1, sites, kinds, sites, kinds).sum(axis=(1, 3))
        total[0] = 0
        for small, weight in weights.items():
            places = sum(prod(max(0, int(L) - l + 1) for L, l in zip(name, sides))
                         for sides in orientations(small, len(name)))
            total = total - places*weight[:len(total)]
        weights[name] = total

    for d in range(2, 7):
        # The box with sides 2, 2, 2 is needed from three dimensions on and has x⁷ as its last order.
        order = 9 if d == 2 else 7
        chi_inverse = sum(len(orientations(name, d))*weight[:order+1]
                          for name, weight in weights.items() if len(name) <= d)
        chi_inverse[0] = np.eye(kinds, dtype=int)
        c = np.array([c_A, 1 - c_A] if law == "site" else [1])
        chi[f"{law}{quarter}d{d}"] = [(c @ matrix).sum() for matrix in inverse(chi_inverse)]

for row in reference:
    calculated = Fraction(chi[row["model"]][int(row["power"])])
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
