"""Compare with Hamer and Irving, J. Phys. A 17, 1649 (1984), Tables 1 to 3.

  energy, chi, gap    coefficients of xⁿ in the energy per site ω₀/N, the susceptibility
                      χ = -(1/N) ∂²ω₀/∂h² and the gap F = ω₁ - ω₀, Table 1
  chi_position_N_M    the critical point x_c, from the [N/M] Padé approximant to d ln χ/dx
  chi_exponent_N_M    the exponent γ in χ ~ (x_c - x)^-γ, from the same approximant, Table 2
  gap_position_N_M    the same for the gap, where F ~ (x_c - x)^ν, Table 3
  gap_exponent_N_M
The critical point is the first pole on the positive real axis. The residue there is -γ for
χ and ν for F. An [N/M] approximant uses the series through x^(N+M+1), which is the
power listed in reference.csv.
"""
import csv
import json
from fractions import Fraction
import glc

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

for row in reference:
    series, *pade = row["observable"].split("_")  # for example chi, or chi_position_2_1
    power = int(row["power"])
    coefficients = [Fraction(c) for c in result[row["model"]][series]]
    if series == "energy":
        coefficients[0] += 1  # the constant in H

    if pade:
        quantity, N, M = pade[0], int(pade[1]), int(pade[2])
        fit = glc.dlog_pade([float(c) for c in coefficients[:power+1]], N, M)
        x_c = min(z.real for z in fit.poles if abs(z.imag) < 1e-10 and z.real > 0)
        if quantity == "position":
            calculated = x_c
        else:
            residue = glc.pade_residue(fit, x_c).real
            calculated = -residue if series == "chi" else residue
    else:
        calculated = coefficients[power]

    residual = Fraction(calculated) - Fraction(row["source"])
    row.update(actual=float(calculated), residual=float(residual),
               status="match" if abs(residual) <= Fraction(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")
