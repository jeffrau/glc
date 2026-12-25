"""Compare with Ferer, Phys. Rev. B 4, 3964 (1971), Table I.

The table lists the coefficients K(l,m,n; i,j) in Eq. (3.4),
    1/(3Γ(k)) = Σ K(l,m,n; i,j) t_xˡ t_yᵐ t_zⁿ vⁱ hʲ,  t_x = 2cos(k_x a/√2),
where Γ(k) is the Fourier transform of the correlation Γ(r). In reference.csv "fcc110" stands
for (l,m,n) = (1,1,0), "zero" for j = 0, "quadratic" for j = 2, and the power is i.
The table labels two terms of the (0,0,0) row v⁴. The second one is v⁵.
"""
import csv
import json
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Work with 3Γ on a periodic box. At order 7 no correlation or product of correlations
# reaches further than 7 steps along an axis, so a box of 16 steps is large enough.
L = 16
zero = np.zeros((8, L, L, L))       # terms v⁰ to v⁷ of 3Γ(r) at h = 0
quadratic = np.zeros((5, L, L, L))  # terms v⁰ to v⁴ of the coefficient of h²

for x, y, z, series in result["0"]:
    zero[:, x, y, z] = 3*np.array(series)

# At order k the coefficients are polynomials in (mH)² of degree k/2 or less.
# The linear term belongs to vᵏ⁻² h².
fields = [float(mH) for mH in result]
samples = np.zeros((len(fields), 7, L, L, L))
for sample, pairs in zip(samples, result.values()):
    for x, y, z, series in pairs:
        sample[:, x, y, z] = 3*np.array(series[:7])
for k in range(2, 7):
    values = samples[:, k].reshape(len(fields), -1)
    fit = np.polynomial.polynomial.polyfit(np.square(fields), values, k//2)
    quadratic[k-2] = fit[1].reshape(L, L, L)

def times(a, b):
    """Product of two power series in v."""
    return np.array([sum(a[j]*b[n-j] for j in range(n+1)) for n in range(min(len(a), len(b)))])

# Invert 3Γ = G + h² Q at every wavevector: 1/(3Γ) = 1/G - h² Q/G² + ...
G = np.fft.fftn(zero, axes=(1, 2, 3)).real
Q = np.fft.fftn(quadratic, axes=(1, 2, 3)).real
inverse = [1/G[0]]
for n in range(1, len(G)):
    inverse.append(-sum(G[j]*inverse[n-j] for j in range(1, n+1)) / G[0])
inverse = np.array(inverse)

# Back in real space, Σ_r K(r) exp(ik·r) is a sum of products of 2cos(lq), or 1 for l = 0.
# Row l of the matrix writes 2cos(lq) in powers of t = 2cos(q).
powers = np.zeros((8, 8))
powers[0, 0] = 1
for l in range(1, 8):
    powers[l, :l+1] = 2*np.polynomial.chebyshev.cheb2poly([0]*l + [1]) / 2.0**np.arange(l+1)

K = {}
for name, series in [("zero", inverse), ("quadratic", -times(times(inverse, inverse), Q))]:
    octant = np.fft.ifftn(series, axes=(1, 2, 3)).real[:, :8, :8, :8]
    K[name] = np.einsum("nxyz,xa,yb,zc->nabc", octant, powers, powers, powers)

for row in reference:
    l, m, n = map(int, row["model"].removeprefix("fcc"))
    calculated = K[row["observable"]][int(row["power"]), l, m, n]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
