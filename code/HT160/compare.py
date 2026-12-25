"""Compare with Tucker, J. Phys. C 12, 1533 (1979), Eqs. (8)–(11), (16) and (17).

With J₀ = 2 and ħ = 1 the prefactor (J₀/2ħ)⁶ is 1. The sixth moments are polynomials in
G = J₊/J₀ and the concentrations, times sums of cosines over equivalent directions such as
    Σ_x = cos k_x + cos k_y + cos k_z,  Σ_x,y = cos k_x cos k_y + cos k_y cos k_z + cos k_z cos k_x.
In reference.csv the model gives the dilution, the spin axis and the direction ("110" is Σ_x,y,
"000" the constant). The observable gives the powers of G and of the concentrations.

A moment is a sum over sets s of switches (the c⁺ and c⁰ of the bonds), each with a weight w(s)
that is present only if all the switches in s are on. Averaging gives w(s) times
    site dilution                  c^(number of sites the bonds touch),
    bond dilution, model (a)       c^(number of bonds), "shared",
    bond dilution, model (b)       c₊^(number of c⁺) c₀^(number of c⁰), "split".
The paper writes model (a) as a difference from site dilution. reference.csv has the total, and
includes the 1/2 in front of Eqs. (9) and (17). The term -104 c₊³ c₀3 of Eq. (17) is read as c₀³.
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

G = np.arange(4)
totals = defaultdict(lambda: np.zeros(4))  # values at the four G
for shape in result:
    bonds, positions = shape["bonds"], shape["positions"]
    n = len(positions[0])
    # The weight of a set is its moment minus the weights of all smaller sets in it.
    w = np.array([np.zeros((4, n, 2))] + shape["moments"])
    w = w.reshape((2,)*(2*len(bonds)) + (4, n, 2))
    for switch in range(2*len(bonds)):
        off, on = np.moveaxis(w, switch, 0)
        w = np.stack([off, on - off], axis=switch)

    for switches in product((0, 1), repeat=2*len(bonds)):
        c_plus, c_zero = switches[::2], switches[1::2]
        used = [bond for bond, p, z in zip(bonds, c_plus, c_zero) if p or z]
        if len({site for bond in used for site in bond}) < n:
            continue  # belongs to a smaller cluster
        concentrations = {"site": (n, 0), "shared": (len(used), 0), "split": (sum(c_plus), sum(c_zero))}
        for cluster in positions:
            for site, R in enumerate(cluster):
                if R[0] >= R[1] >= R[2] >= 0:  # one of each set of equivalent directions
                    # The sites ±R_x, ±R_y, ±R_z add up to a factor 2 cos for each nonzero one.
                    signs = 2**np.count_nonzero(R)
                    for a, axis in enumerate("xz"):
                        for dilution, powers in concentrations.items():
                            model = f"{dilution},{axis},{R[0]}{R[1]}{R[2]}"
                            totals[model, powers] += signs * w[switches][:, site, a]

terms = {}
for (model, (p, q)), values in totals.items():
    # Rotating one sublattice by π about z changes the sign of G and of Sˣ on that sublattice.
    # The xx moment is then odd in G when R joins the two sublattices. All others are even.
    _, axis, R = model.split(",")
    odd = sum(map(int, R)) % 2 if axis == "x" else 0
    fit = np.polynomial.polynomial.polyfit(G[odd:]**2, 4*values[odd:]/G[odd:]**odd, 3 - odd)
    # Commutators of H with products of σ = 2S have integer coefficients for integer G, so four
    # times the moment is an integer polynomial.
    for k, c in enumerate(np.rint(fit)):
        terms[model, f"{2*k + odd},{p},{q}"] = Fraction(int(c), 4)

for row in reference:
    calculated = terms.pop((row["model"], row["observable"]))
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual, status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("terms that are not in the paper:", [term for term, c in terms.items() if c])
