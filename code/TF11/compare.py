"""Compare with Yanase, J. Phys. Soc. Jpn. 42, 1816 (1977), Table I and Fig. 1.

With m_n⁽ᵗ⁾ the coefficient of (J/Δ)ⁿ in the sum of |R|ᵗ times the correlation function, the
paper forms the ratios R_n = m_n⁽²⁾/m_n⁽⁰⁾ and the coefficients Q_n in Eq. (17),
    ∂ ln Σ_n R_n xⁿ / ∂ ln x = Σ_n Q_n xⁿ,  x = J/Δ.
If the correlation length diverges with exponent ν, Q_n tends to 1 + 2ν. Eq. (18) defines
ν_n = (Q_n - 1)/2. A series through x⁷ gives Q_n up to n = 6 only, since R_0 = 0. The last
column of Table I is therefore taken as Q_6, and column n as Q_(n-1).

  nu(2,0)  Table I, ν_n at zero temperature, with five decimals. On the triangular lattice the
           entries n = 5 and 7 are one unit too small in the last digit and do not agree. They
           seem to have been cut off, not rounded.
  Fig1     Fig. 1, the curves n = 4, [ν_n(θ) - ν_n(T=0)] / [ν_n(Δ=0) - ν_n(T=0)] against
           θ = arccot(βΔ/2) in degrees.
A constant factor in the correlation function or in the distance does not change ν_n.
"""
import csv
import json
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def exponents(chi):
    """ν_n from chi[u][n], the coefficient of Jⁿ in the susceptibility between planes 0 and u.

    The numbering of the planes repeats after len(chi), so u stands for the smaller of the two
    distances.
    """
    u = np.arange(len(chi))
    distance = np.minimum(u, len(chi) - u)
    R = (distance**2 @ chi) / np.sum(chi, axis=0)
    # Eq. (17) multiplied out is n R_n = Σ_k Q_k R_(n-k), with k from 0 to n-1.
    Q = []
    for n in range(1, len(R)):
        Q.append((n*R[n] - sum(Q[k]*R[n-k] for k in range(n - 1))) / R[1])
    return {n: (Q[n-1] - 1)/2 for n in range(1, len(R))}

def nu_4(chi):
    """ν_4 from chi[J][u], with the powers J⁰ to J⁴ of the polynomial through all values of J."""
    fits = [Chebyshev.fit(result["J"], y, len(y) - 1).convert(kind=Polynomial).coef[:5]
            for y in np.transpose(chi)]
    return exponents(fits)[4]

values = {}
for lattice, waves in result["ground state"].items():
    # Fourier transform from the wavevectors j/14, j = 0 to 7, to 14 planes.
    ground_state = exponents(np.fft.irfft(waves, 14, axis=0))
    for n in range(3, 8):
        values[lattice, "nu(2,0)", n] = ground_state[n]

    thermal = result["thermal"][lattice]
    no_field = nu_4(np.array(thermal["Delta=0"])[:, :, 0])
    for i, theta in enumerate(result["theta"]):
        nu = nu_4(np.array(thermal["Delta=1"])[:, :, i])
        fraction = (nu - ground_state[4])/(no_field - ground_state[4])
        values[lattice, f"Fig1{lattice}", theta] = fraction

for row in reference:
    calculated = values[row["model"], row["observable"], int(row["x"] or row["power"])]
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
