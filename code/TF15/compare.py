"""Compare with Oitmaa, Plischke and Winchester, Phys. Rev. B 29, 1321 (1984).

  alpha^k, f0 ... f3  Table I. Coefficients of αᵏ, with α = Γ/J, in <ωⁿ>_k/(2J)ⁿ on the
                      face-centred cubic lattice. f0 is the part without k, and f₁, f₂, f₃ are
                      the averages of exp(ik·R) over the 12, 6 and 24 first, second and third
                      neighbours. By Eq. (6) the coefficient is μ_n(R) times that number.
  G3-22, c4_2         Appendix. The number C in the term C(4,2) of graph G₃ with initial and
                      final site 2, for four factors J and two factors Γ. The text gives the
                      term as C Jᵐ Γⁿ. A single spin has μ₂ = (2Γ)² and the paper lists 1(0,2),
                      so a factor 2ᵐ⁺ⁿ is left out, as in Table I.
  1c-2, p1_44         Fig. 1(c). 2Γ F(ω) against ω/2Γ for the chain with Γ/J = 2, from the
                      [4,4] Padé approximant.
  2c-2, p2_44         Fig. 2(c). C(τ) against τ = 2Γt, the Fourier transform of F(ω).
The captions name the kind of dash for [4,4], [4,5] and [5,5], and the points are labelled that
way. Most points for [4,4] and [4,5] disagree. All of them agree if the two are interchanged.

Nine integers disagree.
  Appendix  352 and 270 for the pairs (2,2) and (2,3) of G₈ belong to the other pair. G₁₅ has 0
            and not 5040 for (1,3). A graph is missing, three triangles that share a bond.
  Table I   950 lacks the last digit of 9504. 6203952 follows from the 352 of G₈ at the wrong
            pair. 76032 counts the sites (1,2) of G₈ in one order only, and 1864896 does
            so for G₈ and G₁₁ and lacks the 352 at (2,3). 66949560 and 22726656 are explained
            only in part.
"""
import csv
import json
from functools import cache
from math import comb
import numpy as np

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

alpha = np.array(result["alpha"], dtype=float)

def powers_of_alpha(moments, n):
    """Coefficients of α⁰, α², ..., α¹² in the moment of order n. They are integers."""
    values = np.array(moments)[:, n//2]
    return np.rint(np.linalg.solve(np.vander(alpha**2, increasing=True), values))

@cache
def spectral_function(l, m):
    """F as a function of φ, for ω = 2λ cos φ. Units 2Γ = 1.

    The moments are the coefficients of 1/ωⁿ⁺¹ in the transform of F(ω), Eq. (16). Eq. (17),
    ω = ζ + λ²/ζ, turns ζ times this series into a power series in u = 1/ζ². It is replaced by
    its [l,m] Padé approximant. This variable is inferred: [5,5] then takes the moments up to
    20, all that the paper has. Real ω between -2λ and 2λ are the circle ζ = λ exp(iφ).
    """
    lam = 1.0  # caption of Fig. 1(c)
    # 2J = 1 is the unit in result.json, and 2Γ = 2 in it.
    moments = [mu/2.0**(2*j) for j, mu in enumerate(result["chain"])]
    c = [sum(moments[j] * comb(k + j, k - j) * (-lam**2)**(k - j) for j in range(k + 1))
         for k in range(l + m + 1)]
    at = lambda k: c[k] if k >= 0 else 0
    q = np.linalg.solve([[at(l + i - j) for j in range(1, m + 1)] for i in range(1, m + 1)],
                        [-c[l + i] for i in range(1, m + 1)])
    q = [1, *q]
    p = [sum(q[j]*at(k - j) for j in range(min(k, m) + 1)) for k in range(l + 1)]

    def F(phi):
        zeta = lam*np.exp(1j*phi)
        u = 1/zeta**2
        return -np.imag(np.polyval(p[::-1], u)/np.polyval(q[::-1], u)/zeta)/np.pi
    return F

for row in reference:
    model, observable, n = row["model"], row["observable"], int(row["power"])
    if observable.startswith("f"):
        neighbours = {"f0": 1, "f1": 12, "f2": 6, "f3": 24}[observable]
        k = int(model.removeprefix("alpha^"))
        calculated = neighbours * powers_of_alpha(result["fcc"][observable], n)[k//2]
    elif observable.startswith("c"):
        graph, pair = model.split("-")
        k = int(observable.split("_")[1])
        calculated = powers_of_alpha(result["graphs"][graph][pair], n)[k//2]
    else:
        figure, pade = observable.split("_")
        F = spectral_function(int(pade[0]), int(pade[1]))
        x = float(row["x"])
        if figure == "p1":
            calculated = F(np.arccos(x/2)) if abs(x) < 2 else 0
        else:
            # C(τ) = ∫ F(ω) cos(ωτ) dω with ω = 2 cos φ, on 4096 intervals of φ.
            phi = (np.arange(4096) + 1/2)*np.pi/4096
            calculated = np.mean(F(phi)*np.cos(2*np.cos(phi)*x)*2*np.sin(phi))*np.pi
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
print("three triangles that share a bond, C(8,4) between the ends of that bond:",
      powers_of_alpha(result["graphs"]["three triangles"]["12"], 12)[2])
