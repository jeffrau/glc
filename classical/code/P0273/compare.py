"""Compare with Shender, J. Phys. C 13, L339 (1980), Table 1.

The table lists C/N = Σ_n C_n Kⁿ, with C_n = n(n-1) times the coefficient of Kⁿ in the
average of log Z over the axes, per spin. Each pair of neighbours is counted once in H,
as the printed C_2 requires. The paper gives its decimals to within 0.0001.

The simple cubic C_4 is printed as 11/5 and the calculation gives 11/15. This lattice and the
triangular one both have three bonds and three loops of four bonds per spin, so their C_4
must be equal, and the triangular one is printed as 11/15.

For given axes let x = ξ_i·ξ_j on each bond. Expanding in tanh(Kx),
    log Z = N log 2 + Σ_bonds log cosh(Kx) + log(1 + Σ_G Π_(bonds of G) tanh(Kx)),
where G runs over the graphs with an even number of bonds at every site. Through K⁷
the logarithm leaves the simple loops and these combinations of two loops:
    a triangle with itself                               weight -1/2   K⁶
    two triangles sharing a bond                         weight -1     K⁶
    a triangle and a square sharing one bond             weight -1     K⁷
    a triangle and a square sharing two bonds            weight -1     K⁷
    a bond uv and three two-bond paths from u to v       weight -2     K⁷
The last graph is even and splits into a triangle and a square in three ways, 1 - 3 = -2.
Two loops that meet only at one site cancel.
"""
import csv
import json
from fractions import Fraction as F
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def power(series, n):
    """A power series to the n-th power, through K⁷."""
    out = np.array([F(1)] + [F(0)]*7)
    for _ in range(n):
        out = np.convolve(out, series)[:8]
    return out

tanh = np.array([0, F(1), 0, F(-1, 3), 0, F(2, 15), 0, F(-17, 315)])
log_cosh = np.array([0, 0, F(1, 2), 0, F(-1, 12), 0, F(1, 45), 0])

# For two random axes x is uniform between -1 and 1, so <x^k> = 1/(k+1) for even k.
mean = [F(1, k + 1) if k % 2 == 0 else F(0) for k in range(9)]
log_cosh_mean = np.array([log_cosh[k]*mean[k] for k in range(8)])
x_tanh_mean = np.array([tanh[k]*mean[k+1] for k in range(8)])

# <x_12² x_23² x_31²> for three random axes. Averaging ξ_2 first leaves <x²(1 + 2x²)>/15.
triangle_squared = (mean[2] + 2*mean[4])/15

series = {}
for lattice, log_Z in result.items():
    # Parallel axes: log Z = log 2 + bonds·log cosh K + Σ_n c[n] tanhⁿK per spin.
    rest = np.array([F(c) for c in log_Z])
    bonds = 2*rest[2]
    rest = rest - bonds*log_cosh
    c = [0]*8
    for n in range(3, 8):
        c[n] = rest[n]
        rest = rest - c[n]*power(tanh, n)

    # Numbers per spin of the combinations listed above.
    common = 3*c[3]/bonds  # triangles on each bond
    two_triangles = bonds*common*(common - 1)/2
    one_shared = 4*c[4]*common - 4*two_triangles
    two_shared = 2*two_triangles
    three_paths = bonds*common*(common - 1)*(common - 2)/6

    # Numbers per spin of simple loops with n bonds.
    loops = list(c)
    loops[6] += c[3]/2 + two_triangles
    loops[7] += one_shared + two_shared + 2*three_paths

    # Average over the axes. Integrating out the axis ξ_2 between two bonds replaces
    # ξ_1·ξ_2 ξ_2·ξ_3 by ξ_1·ξ_3/3. A loop of n bonds therefore gives 3<x tanh(Kx)>ⁿ,
    # up to a correction from the third harmonic that starts at K³ⁿ.
    average = bonds*log_cosh_mean
    for n in range(3, 8):
        average = average + loops[n]*3*power(x_tanh_mean, n)
    average[6] -= c[3]/2*triangle_squared + two_triangles*mean[4]/9
    average[7] -= (one_shared + 2*three_paths)*mean[4]/27 + two_shared*triangle_squared/3

    series[lattice + "axis"] = [n*(n - 1)*average[n] for n in range(8)]

for row in reference:
    calculated = series[row["model"]][int(row["power"])]
    residual = calculated - F(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= F(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
