"""Compare with Singh and Gelfand, Phys. Rev. Lett. 61, 2133 (1988) and errata 62, 116 and 63, 1442.

The paper gives critical points and exponents with error bars, for (Figs. 1 and 2)
    A    λ = 1, β = 0     M ~ (Δc - Δ)^β_M ("beta") and structure factor ~ (Δc - Δ)^-γs
    M    Δ = 1, β = 0     μ0 ~ (λc - λ)^-γs,  μ2 ~ (λc - λ)^-(γs + 2ν),  χᶻᶻ ~ (λc - λ)^-γ
    R    Δ = 1, β = 1     the same exponents, with λc = 1 known exactly
    B50  Δ = 1, β = 50    the same exponents, with λc = 1
    C    Δ = ∞, β = 0     λc only, as corrected in the second erratum
The authors used ratio methods and differential approximants and do not give the details. Here
the estimates come from Padé approximants [m/n] to the logarithmic derivative f'/f,
    λc        its first pole on the positive axis. At M and C from μ2 ("critical moment") and
              from ξ² = μ2/μ0 ("critical length").
    exponent  at A, the residue at that pole. Otherwise the approximant to (λc - λ) f'/f at λc,
              with λc from μ2 at M and λc = 1 at R and B50.
They use every order: [4/4] and [4/3] in Δ² at A, and [2/2] elsewhere. The column "alternate" has
[3/5] and [3/4], or [1/3]. The first pole of that [3/4] is spurious, with a residue of zero, so the
alternate γs at A has no meaning. Nothing is graded. The reference file has the error bars as
tolerances.
"""
import csv
import json
from math import sqrt
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def singularity(f, m, n):
    """First positive pole of the [m/n] approximant to f'/f, and its residue."""
    fit = f.dlog_pade(m, n)
    pole = min((p for p in fit.poles if p.real > 0 and abs(p.imag) < 1e-10), key=lambda p: p.real)
    return pole.real, glc.pade_residue(fit, pole).real

def exponent(f, critical, m, n):
    """γ for f ~ (critical - λ)^-γ. None if the approximant has a pole before the critical point."""
    derivative = f.derivative()/f
    fit = (glc.Series([critical, -1, 0, 0, 0])*derivative).pade(m, n)
    if any(0 < p.real <= critical and abs(p.imag) < 1e-10 for p in fit.poles):
        return None
    return fit.evaluate(critical)

def estimates(m):
    """All the estimates, with numerators of degree m at A and m - 2 elsewhere."""
    values = {}
    # Both series are even in Δ. The structure factor starts at Δ².
    M = glc.Series(result["A"]["moment"][::2])
    structure = glc.Series(result["A"]["structure"][2::2])
    position, values["A", "beta"] = singularity(M, m, 8 - m)
    values["A", "critical"] = sqrt(position)
    values["A", "gamma_s"] = -singularity(structure, m, 7 - m)[1]

    m, n = m - 2, 6 - m
    for point in ("M", "C", "R", "B50"):
        series = {name: glc.Series(c) for name, c in result[point].items()}
        critical = 1
        if point in ("M", "C"):
            critical = singularity(series["mu2"], m, n)[0]
            values[point, "critical moment"] = critical
            values[point, "critical length"] = singularity(series["mu2"]/series["mu0"], m, n)[0]
        if point != "C":
            for name, f in [("gamma_s", "mu0"), ("gamma_s+2nu", "mu2"), ("gamma", "chi")]:
                values[point, name] = exponent(series[f], critical, m, n)
    return values

best, alternate = estimates(4), estimates(3)
for row in reference:
    key = row["model"], row["observable"]
    row.update(alternate=alternate[key], actual=best[key],
               residual=best[key] - float(row["source"]), status="ungraded")
    print(f"{key[0]:4}{key[1]:16} {best[key]:8.4f}   paper {row['source']} ± {row['tolerance']}")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
