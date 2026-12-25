"""Compare with Orain et al., Phys. Rev. Lett. 118, 237203 (2017), Fig. 3, its inset and Fig. S2.

Each line is a fit to the susceptibility measured at a field H of 7 T,
    Fig. 3                 A χ(T) + C,
    inset and Fig. S2      A χ(T) + B M₁(T + θ', H)/H + C,
with the parameters in Tables SI and SII. χ = M/H belongs to the kagome layers and M₁ to a free
spin 1 with g₁ = 1.7. Fig. S2 shows √T times the sum. The supplement has T + θ' in the text and
T - θ' in Eq. (3). T + θ' is used here. The paper calls the coupling of the spins 1 ferromagnetic,
which needs T + θ' for its negative θ', and only this sign reproduces the inset. Column actual_eq3
has T - θ'.

χ is extrapolated as in Bernu and Lhuillier, Phys. Rev. Lett. 114, 057201 (2015), units k_B = 1.
1. log Z at fixed h = gμ_B H gives the entropy per spin s as a series in the energy e.
2. s is singular at the ground state energy e₀. With a specific heat C ~ T^α, the function
       G(e) = s^(1+1/α) / (e - e₀)
   is regular there. With a gap, which the paper calls α = 0, the regular function is
       G(e) = (e - e₀) d/de [s/(e - e₀)].
3. Each Padé approximant of G gives s(e, h), and then
       1/T = ∂s/∂e  and  M = -∂f/∂h at fixed T = T ∂s/∂h at fixed e.
   Eq. (1) of the letter and Eq. (4) of the supplement leave out the minus sign.
4. e₀ does not depend on h. This makes χ = 0 at T = 0, which the paper imposes.

The paper does not give e₀ or say which approximants it draws. Here e₀ is where the approximants
at h = 0 agree best with each other, and χ is the median of the approximants. So no point is
graded. Other columns have the lowest and highest approximant, and the median with e₀ moved by
0.002 J, where J = (J_△ + J_▽)/2. "allowance" is 2.5 pixels in Fig. 3 and 4 in the others.
"""
import csv
import json
from fractions import Fraction
from math import factorial, log, prod
import numpy as np
from numpy.polynomial.polynomial import polyder, polyval
import glc

# J_△, J_▽ (K), A, C (cm³/mol), B, θ' (K) for each figure and α.
parameters = {
    ("Fig3", 0): (84, 49, 1.31, -2.6e-4, 0, 0),
    ("Fig3", 1): (73, 37, 1.06, -2.11e-5, 0, 0),
    ("Fig3", 2): (68, 37, 1.02, 1.92e-5, 0, 0),
    ("inset", 1): (58, 33, 6.28, 6.6e-4, 0.35, -8),
    ("S2", 1): (58, 33, 6.28, 6.6e-4, 0.35, -8),
    ("S2", 2): (60, 21, 6.24, 8.7e-4, 0.24, -10.5),
}
muB = 0.6717138  # K/T
H = 7            # T
h = 2*muB*H      # g = 2 in the kagome layers
g1 = 1.7

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def series_at(J_up, J_down):
    """Coefficients of βⁿ in log Z and its second and fourth field derivatives."""
    # The coefficient of βⁿhᵐ is (J_△ + J_▽)^(n-m) times a polynomial in J_△J_▽/(J_△ + J_▽)².
    # The seven ratios in result.json determine it by Lagrange interpolation.
    ratio = lambda a, b: Fraction(a*b, (a + b)**2)
    known = {tuple(map(int, key.split(","))): value for key, value in result.items()}
    wanted = ratio(J_up, J_down)
    weight = {p: prod((wanted - ratio(*q))/(ratio(*p) - ratio(*q)) for q in known if q != p)
              for p in known}
    series = {}
    for i, m in enumerate([0, 2, 4]):
        series[m] = np.array([
            float(sum(weight[p] * Fraction(known[p][i][n]) * Fraction(J_up + J_down, sum(p))**(n-m)
                      for p in known)) for n in range(13)])
    series[0][0] = log(2)  # GLC's rational series has 0 here
    return series

# Energies from infinite temperature, e = 0, to near e₀, with x = e/e₀ and y = 1 - x = exp(-w).
w = np.linspace(0, 20, 20001)
y = np.exp(-w)
x = 1 - y

def approximants(series, h, alpha, e0):
    """Padé approximants of G in x, up to a constant factor, by the degree of the numerator."""
    log_Z = sum(series[m] * h**m/factorial(m) for m in series)
    s = glc.entropy_energy_series(log_Z.tolist()).coefficients * e0**np.arange(13)
    # The cumulative sum of the coefficients divides a series by 1 - x.
    if alpha:
        G = np.cumsum(glc.Series(s.tolist()).power(1 + 1/alpha).coefficients)
    else:
        G = polyder(s) + np.cumsum(s)[:-1]
    fits = {}
    for L in range(len(G)):
        try:
            fit = glc.pade(G.tolist(), L, len(G) - 1 - L)
        except ValueError:
            continue
        # Keep the physical ones, where G has no pole and T falls steadily as e goes down to e₀.
        _, beta = entropy(fit, alpha, e0)
        poles = [z for z in fit.poles if 0 < z.real <= 1 and abs(z.imag) < 1e-7]
        if np.all(np.diff(beta) > 0) and not poles:
            fits[L] = fit
    return fits

@np.errstate(all="ignore")  # unphysical approximants
def entropy(fit, alpha, e0):
    """s and ds/de = 1/T from an approximant of G."""
    P, Q = np.array(fit.numerator), np.array(fit.denominator)
    G = polyval(x, P)/polyval(x, Q)
    if alpha:
        s = (G*y)**(alpha/(alpha+1))
        dlogG_dx = polyval(x, polyder(P))/polyval(x, P) - polyval(x, polyder(Q))/polyval(x, Q)
        ds_dx = alpha/(alpha+1) * s * (dlogG_dx - 1/y)
    else:
        # G = d(s/y)/dw, integrated with the trapezoidal rule from s = ln 2.
        s_over_y = log(2) + np.append(0, np.cumsum((G[1:] + G[:-1])/2 * np.diff(w)))
        s = y*s_over_y
        ds_dx = G - s_over_y
    return s, ds_dx/e0

def agreement(series, alpha, e0):
    """Number of pairs of approximants with G the same to about 1% near e₀, at h = 0."""
    G = np.log([[fit.evaluate(u) for u in (0.9, 0.95, 0.99, 1)]
                for fit in approximants(series, 0, alpha, e0).values()])
    distance = np.mean((G[:, None] - G)**2, axis=2)
    return np.triu(1/(1 + distance/0.01**2), 1).sum()

def susceptibility(series, alpha, e0, T):
    """M/H in cm³/mol at temperatures T, one row for each approximant."""
    dh = 0.01
    below, above = [approximants(series, field, alpha, e0) for field in (h - dh, h + dh)]
    chi = []
    for L in below.keys() & above.keys():
        (s1, beta1), (s2, beta2) = entropy(below[L], alpha, e0), entropy(above[L], alpha, e0)
        beta = (beta1 + beta2)[1:]/2
        M = (s2 - s1)[1:]/(2*dh) / beta
        chi.append(1.5 * np.interp(1/T, beta, M)/h)  # N_A (gμ_B)²/k_B = 1.5 cm³ K/mol
    return np.array(chi)

for (panel, alpha), (J_up, J_down, A, C, B, theta) in parameters.items():
    rows = [r for r in reference if (r["panel"], r["alpha"]) == (panel, str(alpha))]
    T, source, allowance = np.array([[float(r[key]) for key in ("temperature_K", "paper", "allowance")]
                                     for r in rows]).T
    series = series_at(J_up, J_down)
    J = (J_up + J_down)/2
    # Try e₀ from -0.42 J to -0.5 J, below which it cannot be. That is the energy per spin if
    # every triangle △ and ▽ were in its own ground state, -3/4 of its exchange.
    e0 = max(-J*np.arange(0.42, 0.5001, 0.0002), key=lambda e0: agreement(series, alpha, e0))

    def line(chi, sign=1):
        z = g1*muB*H/(T + sign*theta)
        # N_A μ_B²/k_B = 0.375 cm³ K/mol, and the last factor is the mean Sᶻ of the spin 1.
        chi_1 = 0.375*g1/(muB*H) * 2*np.sinh(z)/(1 + 2*np.cosh(z))
        return (A*chi + B*chi_1 + C) * (np.sqrt(T) if panel == "S2" else 1)

    chi = susceptibility(series, alpha, e0, T)
    median = np.median(chi, axis=0)
    higher, lower = [np.median(susceptibility(series, alpha, e0 + d*J, T), axis=0) for d in (0.002, -0.002)]
    columns = {"actual": line(median), "residual": line(median) - source,
               "lowest": line(chi.min(axis=0)), "highest": line(chi.max(axis=0)),
               "actual_higher_e0": line(higher), "actual_lower_e0": line(lower)}
    if theta:
        columns["actual_eq3"] = line(median, -1)
    for i, row in enumerate(rows):
        row.update({key: value[i] for key, value in columns.items()}, status="ungraded")

    print(f"{panel}, α = {alpha}: e₀ = {e0/J:.4f} J, {len(chi)} approximants")
    if alpha == 0:
        for field in (0, H):
            # Near e₀, s = -(e - e₀) ln(e - e₀)/Δ, so Δ = |e₀/G(1)|.
            gaps = [-e0/fit.evaluate(1) for fit in approximants(series, 2*muB*field, alpha, e0).values()]
            print(f"  gap at {field} T {np.median(gaps):.2f} K, from {min(gaps):.2f} to {max(gaps):.2f} K")
    for key in columns:
        if key.startswith("actual"):
            inside = abs(columns[key] - source) <= allowance
            print(f"  {key}: {sum(inside)} of {len(T)} points within the allowance,",
                  f"{sum(inside[T > 20])} of {sum(T > 20)} above 20 K")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])  # the last panel, which has every column
    writer.writeheader()
    writer.writerows(reference)
