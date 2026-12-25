"""Compare with Oitmaa, Hamer and Zheng, Series Expansion Methods (2006), Chapter 6.

Coefficients in powers of μ unless noted. A particle is a down spin.
model "bulk", infinite chain:
  omega0 ... omega6   Eq. (6.26), coefficient of cos(nk) in Ω(k) = Σ_δ <ψ₁(m)|σ⁻_{m+δ}|ψ₀> exp(ikδ)
  pair11 ... pair23   Eq. (6.48), irreducible pair matrix element Δ₂(r, δ₁, δ₂) with r = (δ₁+δ₂)/2
model "finite", separations 1 to 4 of two particles with total momentum k:
  h12c3 ...           Eq. (6.50), coefficient of cos(3k/2) in h₁₂, and so on
  level1 ... level4   the four eigenvalues at k = 0, p. 141
model "grid", four relative momenta, total momentum 0, evaluated at μ = 0.1:
  H11 ... H44         Eq. (A7.22)
  E0 ... E3           its eigenvalues. The zero is unphysical.
model "local", the worked examples on two and three sites:
  a, b, c             Eq. (6.21), amplitudes of +++, --+ and -+- in the ground state
  u, v, w, t          Eq. (6.22), amplitudes of -++, +-+, ++- and --- in the particle state ψ₁(1)
  o11 ... o13         Eq. (6.24), <ψ₁(m)|σ⁻_i|ψ₀>
  sum0, sum1, sum2    Eq. (6.25), their sums at fixed i - m
  h211, v211          Eqs. (6.42) and (6.43), two sites: effective Hamiltonian and Δ₂
  h311 ... v313       Eqs. (6.45) and (6.46), the same for three sites, pairs 1 = (2,1), 2 = (3,1), 3 = (3,2)
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

zero = np.zeros(7)  # orders 0 to 6
series = {}

def lowering(cluster):
    """<ψ₁(m)|σ⁻_i|ψ₀> for σ⁻ = Sˣ - iSʸ, by (m, i, distance in cells)."""
    total = defaultdict(lambda: np.zeros(7, dtype=complex))
    for probe, factor in (("x", 1), ("y", -1j)):
        for m, i, distance, c in cluster["amplitudes"][probe]:
            total[m, i, distance] += factor * np.array([complex(*z) for z in c])
    return {key: c.real for key, c in total.items()}

# ---- Infinite chain ----
chain = result["chain"]
amplitude = lowering(chain)
series["bulk", "omega0"] = amplitude[0, 0, 0]
for d in range(1, 7):
    series["bulk", f"omega{d}"] = amplitude[0, 0, d] + amplitude[0, 0, -d]

# Δ₁(d), the hopping by d sites. The diagonal Δ₁(0) is the energy of a particle at rest.
hopping = {d: np.array(c) for _, _, d, c in chain["hopping"]}

# GLC takes a pair at (0, δ₁) to a pair at (R, R+δ₂). Its centre moves by r = R + (δ₂-δ₁)/2.
pairs = [(d1, d2, R + (d2 - d1)/2, np.array(c)) for _, _, d1, _, _, d2, R, c in chain["pairs"]]
for d1, d2, r, c in pairs:
    if r == (d1 + d2)/2:
        series["bulk", f"pair{d1}{d2}"] = c

# ---- Two particles at separations 1 to 4, Eq. (6.37) ----
# This is the book's matrix. It is meant for a ring of eight sites, where separation 4 would
# in fact need an extra factor √2 in h₃₄, because the two ways around the ring are the same pair.
h = np.zeros((5, 4, 4))  # at k = 0, by power of μ
for d1 in range(1, 5):
    for d2 in range(1, 5):
        # Coefficient of cos(nk/2) for each n. Hops by ±d share one cosine.
        cosines = defaultdict(lambda: np.zeros(5))
        for d in (abs(d2 - d1), d1 + d2):
            if d <= 4:  # a hop by d sites starts at μᵈ
                cosines[d] += 2*hopping[d][:5]
        for a, b, r, c in pairs:
            if (a, b) == (d1, d2):
                cosines[int(abs(2*r))] += c[:5]
        for n, c in cosines.items():
            series["finite", f"h{d1}{d2}c{n}"] = c
            h[:, d1-1, d2-1] += c

# Eigenvalues at k = 0 as series. h starts with 4, and the term in μ separates the four levels.
slopes, vectors = np.linalg.eigh(h[1])
h = vectors.T @ h @ vectors
for i in range(4):
    # (h - E)ψ = 0 order by order, with component i of ψ equal to 1.
    energy = [h[0, i, i], slopes[i]]
    psi = [np.eye(4)[i]]
    for n in range(2, 5):
        rest = h[n] @ psi[0] + sum((h[p] - energy[p]*np.eye(4)) @ psi[n-p] for p in range(2, n))
        energy.append(rest[i])
        psi.append(np.array([0 if j == i else rest[j]/(slopes[i] - slopes[j]) for j in range(4)]))
    series["finite", f"level{i+1}"] = energy

# ---- Four relative momenta q, Eq. (A7.21) with N = 4, k = 0 and μ = 0.1 ----
mu = 0.1**np.arange(5)
q = 2*np.pi*np.arange(4)/4
energy = sum(np.cos(q*d) * (c[:5] @ mu) for d, c in hopping.items())
H = (2*np.eye(4) - 2/4) * energy[:, None]
# The book's sum takes δ₁ and δ₂ of both signs, four equal terms for each pair here.
for d1, d2, _, c in pairs:
    H += 4/(2*4) * (c[:5] @ mu) * np.outer(np.cos(q*d1), np.cos(q*d2))
grid = {f"H{i+1}{j+1}": H[i, j] for i in range(4) for j in range(4)}
grid.update({f"E{i}": x for i, x in enumerate(np.sort(np.linalg.eigvals(H).real))})

# ---- Wave functions on three sites ----
def divide(c, a):
    """Quotient of two power series. a starts with 1."""
    quotient = []
    for n in range(7):
        quotient.append(c[n] - sum(quotient[p]*a[n-p] for p in range(n)))
    return quotient

# The expectation values are 2ψ₀(s)ψ₀(+++), so the one for +++ is 2a².
ground = {s: np.array(c)/2 for s, c in result["ground state"].items()}
a = [1]
for n in range(1, 7):
    a.append((ground["+++"][n] - sum(a[p]*a[n-p] for p in range(1, n)))/2)
series["local", "a"] = a
series["local", "b"] = divide(ground["--+"], a)
series["local", "c"] = divide(ground["-+-"], a)
# The amplitudes are ψ₁(m; s)ψ₀(+++). The particle state 1 grows out of -++.
for name, s in (("u", "-++"), ("v", "+-+"), ("w", "++-"), ("t", "---")):
    series["local", name] = divide(dict(result["one particle"][s])[0], a)

amplitude = lowering(result["three sites"])
for m in range(3):
    for i in range(3):
        series["local", f"o{m+1}{i+1}"] = amplitude[m, i, 0]
for d in range(3):
    series["local", f"sum{d}"] = sum(amplitude[m, m+d, 0] for m in range(3-d))

# ---- Two particles on two and three sites ----
for size, name in ((2, "two sites"), (3, "three sites")):
    cluster = result[name]
    E0 = np.array(cluster["energy"])
    E0[0] += size  # the constant 1 per site
    hop = {(m, i): np.array(c) for m, i, _, c in cluster["hopping"]}
    Delta2 = {(i, j, m, n): np.array(c) for i, j, _, m, n, _, _, c in cluster["pairs"]}
    labels = [(0, 1), (0, 2), (1, 2)] if size == 3 else [(0, 1)]
    for x, (i, j) in enumerate(labels, 1):
        for y, (m, n) in enumerate(labels, 1):
            irreducible = Delta2.get((i, j, m, n), zero)
            series["local", f"v{size}{x}{y}"] = irreducible
            # Eq. (6.32) solved for the effective Hamiltonian
            series["local", f"h{size}{x}{y}"] = (irreducible + E0*((i, j) == (m, n))
                + hop[i, m]*(j == n) + hop[i, n]*(j == m) + hop[j, m]*(i == n) + hop[j, n]*(i == m))

for row in reference:
    model, name = row["model"], row["observable"]
    calculated = float(grid[name] if model == "grid" else series[model, name][int(row["power"])])
    residual = calculated - float(Fraction(row["source"]))
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
