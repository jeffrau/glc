"""Compare with El Mendili, Ziman and Zhitomirsky, arXiv:2508.03899v2, Sec. III A.

Eqs. (17) to (22) at J/D = 0.4, in units of D, with γ = (cos kx + cos ky)/2:
  E              ground-state energy per spin, Eqs. (17) and (18)
  L              L-magnon, the terms of Eq. (20) of order λ⁰ and λ²
  L_offset       L-magnon at order λ⁴, the rest of Eq. (20)
  L_gamma2       L-magnon at order λ⁴, the coefficient of γ² in Eq. (19)
  L_cos_product  L-magnon at order λ⁴, the coefficient of cos kx cos ky in Eq. (19)
  T_M_sum, T_Gamma_minus_M_sum   T-magnon, Eq. (22) and the coefficient of γ² in Eq. (21).
                 The paper adds up the orders here, so these are sums through λ⁴.
Every order λⁿ comes with n powers of J and with energy denominators such as 2D + 7J.
LC4T and LC4L are the gaps at k = 0 read from the curves LC-4 of Fig. 2. They are not graded.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

# Published coefficients at order λⁿ.
j = 0.4
a, b, c, d = 2 + 7*j, 2 + 5*j, 1 + 3*j, 1 + 4*j
published = {
    ("E", 0): -2*j - 1,
    ("E", 2): -2*j**2/a,
    ("E", 4): -j**4/a**2 * (1/(6*j) + 4/c + 12/(1 + 6*j) - 46/a + 56/(4 + 13*j)),
    ("L", 0): 4 * 2*j,
    ("L", 2): 4 * (4*j**2/a - 3*j**2/b),
    ("L_offset", 4): 4 * (
        -j**4/b**2 * (9/(8*j) + 11/2 + 2/d - 3/b + 7/a + 7/(2 + 10*j))
        + j**4/a**2 * (1/(3*j) + 4/c + 11/(1 + 6*j) - 61/a - 7/(2 + 10*j) + 56/(4 + 13*j))
        - 7*j**4/((1 + 5*j)*b*a)),
    ("L_gamma2", 4): -2*j**3/b**2 * d,
    ("L_cos_product", 4): -2*j**3/b**2 * 4*j*(3 + 4*j)/d,
    ("T_M_sum", 4): (1 + 911*j/270 + j**2*(16/a - 181/(45*c)) + 4*j**3/3*(1/a**2 - 1/(20*c**2))
                     + j**4/(2*c**3) + j**4/a**2*(9/(1 + 6*j) - 13/a)),
    ("T_Gamma_minus_M_sum", 4): -8*j**2/c * (1 + j/(60*c)*(j + (4 - 33*j)/(3*c))),
}

# γ and cos kx cos ky are 1 and 1 at Γ = (0, 0), 0 and -1 at X = (π, 0), 0 and 0 at
# M = (π/2, π/2). This separates the terms of Eq. (19).
E, L, T = result["E"], result["L"]["0.4"], result["T"]["0.4"]
offset = L["M"][4]
cos_product = L["M"][4] - L["X"][4]
gamma2 = L["Gamma"][4] - offset - cos_product
calculated = {
    ("E", 0): E[0], ("E", 2): E[2], ("E", 4): E[4],
    ("L", 0): L["Gamma"][0], ("L", 2): L["Gamma"][2],  # No dispersion at these orders.
    ("L_offset", 4): offset, ("L_gamma2", 4): gamma2, ("L_cos_product", 4): cos_product,
    ("T_M_sum", 4): sum(T["M"]), ("T_Gamma_minus_M_sum", 4): sum(T["Gamma"]) - sum(T["M"]),
}

# At (π/3, π/3), γ² = cos kx cos ky = 1/4.
print("L-magnon at (π/3, π/3), λ⁴, minus the value from the other three momenta:",
      L["extra"][4] - offset - (gamma2 + cos_product)/4)
print("T-magnon at X minus M, λ⁴, zero in Eq. (21):", T["X"][4] - T["M"][4])

for row in reference:
    if row["x"]:  # a point of Fig. 2 at J/D = x
        mode = row["observable"][-1]
        energies = {float(J): points["Gamma"] for J, points in result[mode].items()}
        value, target, status = sum(energies[float(row["x"])]), float(row["source"]), "ungraded"
    else:
        key = row["observable"], int(row["power"])
        value, target = calculated[key], published[key]
        status = "match" if abs(value - target) <= float(row["tolerance"]) else "mismatch"
    row.update(actual=value, residual=value - target, status=status)

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
graded = [row for row in reference if row["status"] != "ungraded"]
print(sum(row["status"] == "match" for row in graded), "of", len(graded), "agree")
