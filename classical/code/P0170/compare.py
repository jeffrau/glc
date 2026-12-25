"""Compare with Leu, Betts and Elliott, Can. J. Phys. 47, 1671 (1969).

With v = tanh K and q neighbours per site, Eqs. [4.2] and [4.4] list a_n in
    (1/N) ln Z = ln 2 + (q/2) ln cosh K + Σ_n a_n vⁿ,                              (logz)
Eqs. [4.7] and [4.8] the reduced susceptibility in powers of v, and                (chi)
Eqs. [4.3] and [4.5] the heat capacity C/k in powers of K.                        (heat)

Hydrogen peroxide (HP) has two sublattices, and each is a hypertriangular lattice (HT). Summing
over the spin σ at the centre of a three-bond star gives a triangle,
    Σ_σ Π_i (1 + v_HP σ σ_i) = 2 (1 + v_HT³)⁻¹ Π_<ij> (1 + v_HT σ_i σ_j),
    v_HP² = v_HT/(1 - v_HT + v_HT²).
This takes ln Z (logzeven), the even powers of the susceptibility (chieven) and the heat capacity
of hydrogen peroxide further than the expansion on that lattice itself.
"""
import csv
import json
from fractions import Fraction

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def times(a, b):
    """Product of two power series."""
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))]

def substitute(a, x):
    """The power series a_0 + a_1 x + a_2 x² + ..., where x is a power series itself."""
    total = [Fraction(0)]*len(x)
    for c in reversed(a):
        total = times(total, x)
        total[0] += c
    return total

def in_v(a):
    """Rewrite a series in K as a series in v, using K = v + v³/3 + v⁵/5 + ..."""
    return substitute(a, [Fraction(n % 2, max(n, 1)) for n in range(len(a))])

def bonds(q, length):
    """(q/2) ln cosh K = (q/2) (v²/2 + v⁴/4 + v⁶/6 + ...)."""
    return [Fraction(q, 2*n) if n and n % 2 == 0 else 0 for n in range(length)]

ln_Z = {lattice: [Fraction(c) for c in run["ln Z"]] for lattice, run in result.items()}
chi = {lattice: in_v([Fraction(c) for c in run["T chi"]]) for lattice, run in result.items()}
a = {lattice: [x - y for x, y in zip(in_v(ln_Z[lattice]), bonds(q, len(ln_Z[lattice])))]
     for lattice, q in [("peroxide", 3), ("hypertri", 6)]}

# Solve v_HT = v_HP² (1 - v_HT + v_HT²) for v_HT as a series in v_HP².
v_HT = [0, 1]
for n in range(2, len(a["hypertri"])):
    v_HT.append(times(v_HT, v_HT)[n-1] - v_HT[n-1])

# Summing over one HP sublattice leaves half as many spins, on the HT lattice. Therefore
#     2 Σ a_n(HP) v_HPⁿ = Σ a_n(HT) v_HTⁿ - ln(1 + v_HT³),
# with ln(1 + v³) = v³ - v⁶/2 + v⁹/3 - ...
rest = a["hypertri"].copy()
for n in range(3, len(rest), 3):
    rest[n] -= Fraction((-1)**(n//3 - 1), n//3)
a_even = [c/2 for c in substitute(rest, v_HT)]  # Powers of v_HP².

# The even powers of the susceptibility are the correlations within one sublattice.
chi_even = substitute(chi["hypertri"], v_HT[:len(chi["hypertri"])])

# Both routes give the same even powers where they overlap.
assert a_even[:9] == a["peroxide"][::2] and chi_even[:8] == chi["peroxide"][::2]

# ln Z of hydrogen peroxide in powers of K, through K^24, from
#     v = tanh K,  dv/dK = 1 - v².
v = [Fraction(0), Fraction(1)]
for n in range(2, 25):
    v.append(-times(v, v)[n-1] / n)
a_long = [a_even[n//2] if n % 2 == 0 else 0 for n in range(25)]
ln_Z["peroxide"] = substitute([x + y for x, y in zip(a_long, bonds(3, 25))], v)

series = {("peroxide", "logzeven"): a_long,
          ("peroxide", "chieven"): {2*n: c for n, c in enumerate(chi_even)}}
for lattice in result:
    series[lattice, "logz"] = a[lattice]
    series[lattice, "chi"] = chi[lattice]
    series[lattice, "heat"] = [n*(n-1)*c for n, c in enumerate(ln_Z[lattice])]  # K² d²(ln Z)/dK²

for row in reference:
    calculated = series[row["model"], row["observable"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
