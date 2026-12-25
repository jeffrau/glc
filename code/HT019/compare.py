"""Compare with the data archive of Pierre, Bernu and Messio, SciPost Phys. 17, 105 (2024), Ref. [30].

The archive lists integers D_{n,r} for a cell of n_uc spins, Eq. (16), with θ = tanh(βh/2),
    ln Z per spin = ln(2 cosh(βh/2)) + (1/n_uc) Σ_n 1/(2ⁿ n!) Σ_r D_{n,r} θ²ʳ βⁿ.
Its exchange is -J/2 in terms of J in H = Σ J S·S, which turns 1/2ⁿ into Jⁿ/(-4)ⁿ. Then
    C   = Σ_n n(n-1) D_{n,0} (βJ)ⁿ/(n_uc (-4)ⁿ n!),   from C = β² ∂²(ln Z)/∂β²,
    T χ = 1/4 + (1/2) Σ_n D_{n,1} (βJ)ⁿ/(n_uc (-4)ⁿ n!),   from the terms in h².
reference.csv lists these coefficients of βⁿ, or those of χ, which has one more power of β.
With two exchanges "coupling^j" marks the term J1ⁿ⁻ʲ J2ʲ on the square lattice (grid_square)
and Jⁿ⁻ʲ J'ʲ on the triangular lattice (grid_tri).
"""
import csv
import json
from fractions import Fraction
from functools import cache

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def exact(run):
    """C and T χ. Both have degree n in the exchange at order βⁿ."""
    return {"C": [Fraction(c) for c in run["C"]], "Tchi": [Fraction(c) for c in run["chi"][1:]]}

lattice = {name: exact(run) for name, run in result.items() if isinstance(run, dict)}
longer = lattice["square, order 14"]
lattice["square"] = {"C": lattice["square"]["C"] + longer["C"][14:],
                     "Tchi": lattice["square"]["Tchi"] + longer["Tchi"][12:]}

# Models with two exchanges as [(J1, J2), series]. The limits with one exchange come first.
# J2 alone makes two square lattices, and J' alone makes chains.
square = [((1, 0), lattice["square"]), ((0, 1), lattice["square"])]
triangle = [((1, 0), lattice["square"]), ((0, 1), lattice["chain"])]
square += [(run["J"], exact(run)) for run in result["J1-J2 square"]]
triangle += [(run["J"], exact(run)) for run in result["J-J' triangle"]]
families = {"grid_square": square, "grid_tri": triangle}

@cache
def polynomial(family, quantity, n):
    """Coefficients of J1ⁿ⁻ʲ J2ʲ for j = 0..n, from n + 1 pairs of exchanges."""
    equations = [[Fraction(J1)**(n-j) * Fraction(J2)**j for j in range(n+1)] + [run[quantity][n]]
                 for (J1, J2), run in families[family][:n+1]]
    # Exact elimination.
    for k in range(n+1):
        pivot = next(i for i in range(k, n+1) if equations[i][k])
        equations[k], equations[pivot] = equations[pivot], equations[k]
        equations[k] = [x/equations[k][k] for x in equations[k]]
        for i, e in enumerate(equations):
            if i != k and e[k]:
                equations[i] = [x - e[k]*y for x, y in zip(e, equations[k])]
    return [e[-1] for e in equations]

single = {"heisenberg_chain": "chain", "heat_heisenberg": "chain", "heisenberg_square": "square",
          "triangle_1": "triangle", "kagome_1": "kagome", "honeycomb": "honeycomb", "fcc": "fcc",
          "pyrochlore": "pyrochlore", "sc_1_uniform": "sc", "bcc_1_uniform": "bcc"}

for row in reference:
    model, observable, n = row["model"], row["observable"], int(row["power"])
    if model in families:
        quantity, j = observable.split(" coupling^")
        j = int(j)
        if j == 0 or j == n:  # one exchange only
            exchanges, run = families[model][0 if j == 0 else 1]
            calculated = run[quantity][n]
        else:
            calculated = polynomial(model, quantity, n)[j]
    else:
        quantity = "C" if observable == "heat_capacity_over_kB" else "Tchi"
        if quantity == "Tchi":
            n -= 1  # χ has one more power of β than T χ.
        if model == "j1j2_square":  # J1 = 1, J2 = 1/2
            calculated = sum(c/2**j for j, c in enumerate(polynomial("grid_square", quantity, n)))
        elif model in ("triangle_0.5", "triangle_-0.25"):  # J = 1, J' = 1/2 or -1/4
            Jp = float(model.removeprefix("triangle_"))
            calculated = next(run for J, run in triangle if J == [1, Jp])[quantity][n]
        else:
            calculated = lattice[single[model]][quantity][n]
            # The simple cubic and bcc rows for C through β⁷ and T χ through β⁵ have J = -1.
            if model in ("sc_1_uniform", "bcc_1_uniform") and n <= {"C": 7, "Tchi": 5}[quantity]:
                calculated *= (-1)**n

    tolerance = float(row["tolerance"])
    if tolerance > 0:  # Rows with zero tolerance are exact fractions.
        calculated = float(calculated)
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= tolerance else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
