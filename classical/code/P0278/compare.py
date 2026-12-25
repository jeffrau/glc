"""Compare with the series of Ditzian and Kadanoff, Phys. Rev. B 19, 4631 (1979), Table II,
after the five corrections of Palmer and Bantilan, J. Phys. C 18, 171 (1985), Table 1.

    χ_EA = 1 + Σ a W₂^m₂ W₄^m₄ W₆^m₆ (d choose q),  Eq. (1.6b), with Wₙ = [tanhⁿ(J_ij/kT)].
The square brackets average over the bonds. The table lists a for each q, m₂, m₄ and m₆.
In the reference file "axis3four1" means q = 3, m₄ = 1 and m₆ = 0. The power is m₂ + 2 m₄.
This χ_EA is 1 + (1/N) Σ [<S_i S_j>²] with each pair counted once. Eq. (2) of Palmer and
Bantilan counts it twice.

Star-graph expansion. On a finite graph let M_ij = [<S_i S_j>²]. If two parts of the graph
share only site c, then M_ij = M_ic M_cj for i and j on different sides. It follows that
    φ = Σ_ij (M⁻¹)_ij - (number of sites)
is the sum of its values for the parts. So with X = (1/N) Σ_ij [<S_i S_j>²],
    1/X = 1 + Σ_g (number of graphs g per site) × (weight of g)
runs over star graphs only. The weight of g is φ minus the weights of the smaller star
graphs inside g. Graphs of ten bonds are left out. They change only W₂¹⁰ for q = 2 to 5,
which is not compared.

One of the five corrections disagrees. For W₂⁸ W₄ (d choose 3) GLC gives 455040 and the paper
prints 442512. For J_ij = ±J every Wₙ is wⁿᐟ², so the terms of each order add up to one
coefficient of w. With 455040 the printed table gives the w¹⁰ terms of Singh and Chakravarty,
Phys. Rev. B 36, 559 (1987), Table I, for d = 3 and 4. With 442512 it does not.
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb, prod
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# ---- Z and Z <S_i S_j> of a graph as polynomials in the t = tanh(J_ij/kT) of its bonds ----
# Apart from a factor 2 for each site and cosh K for each bond, Z is the sum over all closed
# sets of bonds, with an even number at every site, of the product of their t. Z <S_i S_j> is
# the same for sets with an odd number at i and at j only. Each choice of the "other" bonds
# fixes the chain bonds, so it gives one set. GLC gives both sums at t = ±v for every choice of
# signs. Averaged with the signs of the chosen bonds, only their set remains. Its power of v is
# its number of bonds. The pair i = j gives Z itself, because S_i² = 1.

def times(a, b):
    """Product of two power series, cut at their order."""
    return [sum(a[k]*b[n-k] for k in range(n+1)) for n in range(len(a))]

def in_tanh(series):
    """Turn a series in K = J/kT into one in v, using K = v + v³/3 + v⁵/5 + ..."""
    K = [Fraction(n % 2, max(n, 1)) for n in range(10)]
    total = [0]*10
    for c in reversed(series):
        total = times(total, K)
        total[0] += Fraction(c)
    return total

def polynomials(n, others, runs):
    """Z <S_i S_j> as {(i, j): {(power of t for each bond): coefficient}}. The pair (0, 0) gives Z."""
    values = []
    for run in runs:
        # Leave out ln cosh K = v²/2 + v⁴/4 + ... of every bond. Then Z follows from Z' = (ln Z)' Z.
        logZ = in_tanh(run["log Z"])
        for k in range(2, 10, 2):
            logZ[k] -= Fraction(n - 1 + len(others), k)
        Z = [Fraction(1)]
        for k in range(1, 10):
            Z.append(sum(p*logZ[p]*Z[k-p] for p in range(1, k+1)) / k)
        values.append({(0, 0): Z, **{(i, j): times(Z, in_tanh(c)) for i, j, c in run["pairs"]}})

    terms = {pair: {} for pair in values[0]}
    for used in product([0, 1], repeat=len(others)):
        for i, j in terms:
            # The chain bond from k to k+1 is in the set if an odd number of lines pass over it,
            # counting the chosen bonds and a line from i to j.
            lines = [bond for bond, u in zip(others, used) if u] + [(i, j)]
            chain = [sum(a <= k < b for a, b in lines) % 2 for k in range(n-1)]
            bonds = (*chain, *used)
            terms[i, j][bonds] = 0
            for run, value in zip(runs, values):
                sign = prod(s for s, u in zip(run["signs"], used) if u)
                terms[i, j][bonds] += Fraction(sign, len(runs)) * value[i, j][sum(bonds)]
    return terms

# ---- Average over the bonds ----

def multiply(a, b):
    """Product of two polynomials in the t of all bonds, through 20 powers of t."""
    c = defaultdict(int)
    for p, x in a.items():
        for q, y in b.items():
            if sum(p) + sum(q) <= 20:
                c[tuple(np.add(p, q))] += x*y
    return c

def order(moments):
    return moments[0] + 2*moments[1] + 3*moments[2]

def averages(n, terms):
    """[<S_i S_j>²] as {(m₂, m₄, m₆): matrix}, through order ten."""
    Z = terms[0, 0]
    one = (0,)*len(next(iter(Z)))
    loops = {bonds: -c for bonds, c in Z.items() if bonds != one}
    # 1/Z² = 1 + 2(1-Z) + 3(1-Z)² + ... A loop has at least four bonds, so (1-Z)⁴ is the last term.
    inverse, power = defaultdict(int, {one: 1}), {one: 1}
    for k in range(1, 5):
        power = multiply(power, loops)
        for bonds, c in power.items():
            inverse[bonds] += (k+1)*c

    M = defaultdict(lambda: np.zeros((n, n), dtype=object))
    for (i, j), N in terms.items():
        if i == j:
            continue
        for bonds, c in multiply(multiply(N, N), inverse).items():
            # Odd powers average to zero. None is above 6: N² gives up to 2 and (1-Z)⁴ up to 4.
            if all(p % 2 == 0 for p in bonds):
                moments = tuple(bonds.count(p) for p in (2, 4, 6))
                M[moments][i, j] += c
                M[moments][j, i] += c
    return M

def solve(M, n):
    """Σ_ij (1 + M)⁻¹_ij from (1 + M) x = (1, ..., 1), order by order."""
    x = {(0, 0, 0): np.ones(n, dtype=object)}
    for k in range(1, 11):
        new = defaultdict(lambda: np.zeros(n, dtype=object))
        for a in M:
            for b in x:
                if order(a) + order(b) == k:
                    new[tuple(np.add(a, b))] -= M[a] @ x[b]
        x.update(new)
    return {moments: sum(v) for moments, v in x.items()}

# ---- Number of graphs per site, and inside larger graphs ----

def ways(graph, walk, neighbours):
    """Ways to continue a walk to all sites of a graph, with its other bonds between neighbours."""
    k = len(walk)
    if k == graph["sites"]:
        return 1
    return sum(ways(graph, walk + [site], neighbours) for site in neighbours(walk[-1])
               if site not in walk and all(walk[a] in neighbours(site) for a, b in graph["other bonds"] if b == k))

def inside(small, large):
    """Ways to lay the small graph on the bonds of the large one."""
    n = large["sites"]
    bonds = [(i, i+1) for i in range(n-1)] + [tuple(b) for b in large["other bonds"]]
    neighbours = {i: [a + b - i for a, b in bonds if i in (a, b)] for i in range(n)}
    return sum(ways(small, [start], neighbours.get) for start in range(n))

def per_site(graph, d):
    """Number of copies per site of the hypercubic lattice."""
    if d == 0:
        return 0
    # The site (x, y, ...) has the number x + 20 y + ... By symmetry the first step is along x.
    steps = [sign * 20**axis for axis in range(d) for sign in (1, -1)]
    return 2*d * ways(graph, [0, 1], lambda site: [site + step for step in steps]) // inside(graph, graph)

def in_binomials(values):
    """a_q from values(d) = Σ_q a_q (d choose q) at d = 0, 1, 2, ..."""
    return [sum((-1)**(q-d) * comb(q, d) * values[d] for d in range(q+1)) for q in range(len(values))]

# ---- Assemble the lattice ----
weight, counts = {}, {}
for name, graph in result.items():
    n = graph["sites"]
    weight[name] = defaultdict(int, solve(averages(n, polynomials(n, graph["other bonds"], graph["runs"])), n))
    weight[name][0, 0, 0] -= n
    for smaller in counts:
        copies = inside(result[smaller], graph) // inside(result[smaller], result[smaller])
        for moments, c in weight[smaller].items():
            weight[name][moments] -= copies*c
    # A star graph crosses each of its axes twice, so nine bonds span four axes at most.
    counts[name] = in_binomials([per_site(graph, d) for d in range(5)])

X = []  # for d = 0 to 10
for d in range(11):
    total = defaultdict(lambda: np.zeros((1, 1), dtype=object))
    for name in result:
        copies = sum(comb(d, q)*a for q, a in enumerate(counts[name]))
        for moments, c in weight[name].items():
            total[moments][0, 0] += copies*c
    X.append(solve(total, 1))

for row in reference:
    q, m4 = map(int, row["observable"].removeprefix("axis").split("four"))
    moments = (int(row["power"]) - 2*m4, m4, 0)
    calculated = Fraction(in_binomials([x.get(moments, 0) for x in X])[q]) / 2  # each pair once
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
