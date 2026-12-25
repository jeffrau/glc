"""Compare with Katsura, Prog. Theor. Phys. 20, 192 (1958), Appendix.

With x = exp(-2K), f = x⁻² - 1 and density ρ of minus spins, the magnetization is M = 1 - 2ρ,
and t = ρ(1-ρ) = (1-M²)/4. All tables follow from ln Z(K, C).

  Ω_n       ln Z = ln 2 + 2 ln cosh K + ln cosh C + Σ Ω_nm tanhᵐK tanhⁿC, Eq. (4.4).
            Model m035mi has n = 2i.
  γ_k       free energy at fixed M, Eqs. (6.1) and (6.2),
                F*/kT = ρ ln ρ + (1-ρ) ln(1-ρ) + ln x - Σ_k γ_k tᵏ⁺¹/(k+1).
            Eq. (6.6) gives the part γ_k″ in closed form. The table lists γ_k′/(k+1) in
            powers of f, where γ_k′ = γ_k - γ_k″.
  β_k       Σ_k γ_k tᵏ⁺¹/(k+1) = -8Kρ + Σ_k β_k′ ρᵏ⁺¹/(k+1). The table lists β_k′/(k+1).
  λ_i       Σ_k γ_k tᵏ⁺¹/(k+1) = Σ_i λ_i(t) (-4K)ⁱ/i!, Eq. (8.3).
  b_l       ln Z - 2K - C = Σ_l b_l zˡ with z = x⁴ exp(-2C), Eq. (3.2), in powers of f.
  b̄_l       b_l x⁴ˡ in powers of x (models bbar).
  Γ_j′, Γ_j  Σ_k γ_k′ tᵏ⁺¹/(k+1) in powers of u = tanh[ln(1 + 4ft)/4], Eqs. (7.3) and (7.4),
                = Σ_j Γ_j′(u) [4/(1-M²)]ʲ = Σ_j Γ_j(u) [4M²/(1-M²)]ʲ.

Eight printed values disagree, and the paper contradicts them itself. At x = 1 the coefficients
of b̄_7 and b̄_8 in (A.1) must add up to 1/7 and -1/8, by (A.4). The printed ones do not, and
the ones found here do. The f¹¹ term of γ_8′/9 follows from (A.4) and (A.7) as 84 - 192 - 48 = -156,
where (A.12) prints -39/2. The u¹¹ terms of (A.13) and (A.14) repeat this error. Their u¹³ terms
should be 24 - 6 = 18 by (A.12), where both print -18.
"""
import csv
import json
from fractions import Fraction
from math import comb, factorial
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

N = 15  # Highest power of K, f and u.

def zeros(*shape):
    return np.full(shape, Fraction(0))

def series(c):
    """The coefficients c(n) for n = 0 to N."""
    return np.array([Fraction(c(n)) for n in range(N + 1)])

def times(a, b):
    """Product of two double series, where a[i, j] multiplies Xⁱ Yʲ."""
    c = zeros(*a.shape)
    for i, j in zip(*np.nonzero(a)):
        c[i:, j:] += a[i, j] * b[:len(b)-i, :b.shape[1]-j]
    return c

def powers(a):
    """Matrix whose column j holds the coefficients of the jth power of the series a."""
    P = zeros(len(a), len(a))
    P[0, 0] = Fraction(1)
    for j in range(1, len(a)):
        P[:, j] = np.convolve(P[:, j-1], a)[:len(a)]
    return P

# ln Z without ln 2, as coefficients of Kᵐ Cⁿ.
ln_Z = zeros(N + 1, N + 1)
for n, coefficients in result.items():
    for m, c in enumerate(coefficients[:N+1]):
        ln_Z[m, int(n)] = Fraction(c)

table = {}  # table[model] is an array of coefficients.

# Ω. With v = tanh K, K = v + v³/3 + v⁵/5 + ... and ln cosh K = v²/2 + v⁴/4 + ... The same for C.
artanh = powers(series(lambda n: Fraction(1, n) if n % 2 else 0))
ln_cosh = series(lambda n: Fraction(1, n) if n and n % 2 == 0 else 0)
Omega = artanh @ ln_Z @ artanh.T
Omega[:, 0] -= 2*ln_cosh
Omega[0, :] -= ln_cosh
for i in range(7):
    table[f"m035m{i}"] = Omega[:, 2*i]

# Free energy at fixed M = ∂(ln Z)/∂C. Inverting M(C) gives C(M) = Σ_n c_n M²ⁿ⁺¹ with
# (2n+1) c_n = coefficient of C²ⁿ in (C/M)²ⁿ⁺¹.
M_over_C = ln_Z[:, 2:9:2] * [2, 4, 6, 8]  # in powers of K and C²
X = -M_over_C
X[0, 0] += 1
C_over_M = zeros(N + 1, 4)
C_over_M[0, 0] = Fraction(1)
for _ in range(N + 4):  # 1/(1-X) = 1 + X (1 + X (1 + ...))
    C_over_M = times(X, C_over_M)
    C_over_M[0, 0] += 1
# F*/kT = -ln Z(K, 0) + ∫ C dM. Here -F*/kT in powers of K and M².
minus_F = zeros(N + 1, 5)
minus_F[:, 0] = ln_Z[:, 0]
power = C_over_M
for n in range(4):
    minus_F[:, n+1] = -power[:, n] / ((2*n + 1) * (2*n + 2))
    power = times(times(power, C_over_M), C_over_M)

# Σ_k γ_k tᵏ⁺¹/(k+1) = -F*/kT + ρ ln ρ + (1-ρ) ln(1-ρ) - 2K. The entropy is the term K⁰.
excess = minus_F
excess[0] = Fraction(0)
excess[1, 0] -= 2
# Powers of f, from K = ln(1+f)/4 = f/4 - f²/8 + ...
excess = powers(series(lambda n: Fraction(-(-1)**n, 4*n) if n else 0)) @ excess

# γ_k/(k+1) at fᵐ is gamma[m, k+1] = tree[m, k+1] + star[m, k+1], for γ″ and γ′.
tree, star = zeros(N + 1, N + 1), zeros(N + 1, N + 1)
for m in range(1, N + 1):
    for q in range(1, m + 1):
        tree[m, q] = Fraction(2 * (-1)**m * comb(2*q - 2, q - 1), m*q)
# By Sec. 6, γ_k′ at fᵐ has q = k+1 ≤ m, and m is at most the number of bonds between q sites.
# That is 2q - 2√q rounded down, the table below Eq. (5.6). For m ≤ 15 this leaves q = m-4 to m.
# Dividing the sum over q by (1-M²)ᵐ⁻⁴ therefore gives a polynomial Σ_n d_n M²ⁿ of degree four,
# which is fixed by the terms through M⁸. Expand it in 1-M² = 4t.
for m in range(4, N + 1):
    d = excess[m] - [sum(tree[m, q] * comb(q, n) * (-1)**n / Fraction(4)**q
                         for q in range(1, m + 1)) for n in range(5)]
    for _ in range(m - 4):
        d = np.cumsum(d)  # 1/(1-M²) = 1 + M² + M⁴ + ...
    for q in range(m - 4, m + 1):
        i = q - (m - 4)
        star[m, q] = 4**q * (-1)**i * sum(comb(n, i) * d[n] for n in range(i, 5))
gamma = tree + star
for k in range(3, 10):
    table[f"gamma{k}"] = star[:, k+1]

# β. Expand t^q = ρ^q (1-ρ)^q in ρ.
beta = zeros(N + 1, 19)
for q in range(1, N + 1):
    for i in range(min(q, 18 - q) + 1):
        beta[:, q+i] += (-1)**i * comb(q, i) * gamma[:, q]
for k in range(1, 18):
    table[f"beta{k}"] = beta[:, k+1]

# λ. Powers of K, from f = exp(4K) - 1.
in_K = powers(series(lambda n: Fraction(4**n, factorial(n)) if n else 0)) @ gamma
for i in range(1, 9):
    table[f"lambda{i}"] = in_K[i] * factorial(i) / Fraction(-4)**i

# b_l. The density is ρ = Σ_l l b_l zˡ, and ln z = ln ρ - ln(1-ρ) - Σ_k β_k′ ρᵏ by Eq. (5.5).
# Lagrange inversion gives l² b_l = coefficient of ρˡ⁻¹ in [(1-ρ) exp(Σ_k β_k′ ρᵏ)]ˡ.
exponent = zeros(N + 1, 12)  # Σ_k β_k′ ρᵏ + ln(1-ρ)
exponent[:, 1:] = beta[:, 2:13] * np.arange(2, 13)
exponent[0, 1:] -= [Fraction(1, k) for k in range(1, 12)]
for l in range(1, 13):
    # E = exp(l × exponent), from ρ dE/dρ = l E ρ d(exponent)/dρ.
    E = zeros(N + 1, 12)
    E[0, 0] = Fraction(1)
    for n in range(1, 12):
        for k in range(1, n + 1):
            E[:, n] += Fraction(l*k, n) * np.convolve(exponent[:, k], E[:, n-k])[:N+1]
    b = E[:, l-1] / l**2
    table[f"b{l}"] = b
    if l < 12:  # b_12 has powers of f above 15.
        # x⁴ˡ fᵐ = x⁴ˡ (x⁻² - 1)ᵐ
        bbar = zeros(4*l + 1)
        for m in range(min(N, 2*l) + 1):
            for i in range(m + 1):
                bbar[4*l - 2*i] += (-1)**(m-i) * comb(m, i) * b[m]
        table[f"bbar{l}"] = bbar

# Γ. Since ft = u/(1-u)², fᵐ t^q = [u/(1-u)²]ᵐ (1/t)^(m-q), with j = m-q and 1/t = 4 + 4M²/(1-M²).
in_u = powers(series(lambda n: n))  # u/(1-u)² = u + 2u² + 3u³ + ...
prime = [in_u @ [star[m, m-j] if m >= j else Fraction(0) for m in range(N + 1)] for j in range(5)]
for j in range(4):
    table[f"prime{j}"] = prime[j]
    table[f"Gamma{j}"] = sum(comb(i, j) * 4**(i-j) * prime[i] for i in range(j, 5))

for row in reference:
    calculated = table[row["model"]][int(row["power"])]
    residual = calculated - Fraction(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if residual == 0 else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
