"""Compare with Singh and Huse, Phys. Rev. B 76, 180407(R) (2007), Tables I to IV.

  energy    Table I, energy per site, summed through each order at λ = 1
  bond_A..D Table II, <S_i·S_j>, summed the same way. The weak bonds B and C include the
            factor λ of their coupling, so their first term counts as second order. With this
            reading the bond energies of each column add up to the energy in Table I.
  M1, M2    Tables III and IV. The triplet energies are the eigenvalues of Eq. (2),
                Δ/J = (1 - 5/8 λ²) + (λ/4 + λ²/8) M1 + (λ²/32) M2,
            where z1 = exp(ik·r1) and z2 = exp(ik·r2) are hops by one lattice vector.
            M2_18_z2 is the coefficient of z2 in row 1, column 8.
  gap       the lowest triplet at k = 0, 1 - λ/2 - 7/8 λ², given in the text

Tables III and IV use z1 and z2 in opposite ways. In second order a triplet can only go where two
first-order hops lead. By Table III dimer 1 reaches dimer 8 only through dimer 5, with the phase
z1. Table IV has -z2 there. The comparison takes both tables as printed, with the dimers ordered so
that Table III agrees. The differences then appear in Table IV, and interchanging z1 and z2 there
removes all of them, as the last line of the output shows.

The error is probably in Table III. The same authors number the dimers in Phys. Rev. B 77, 144415
(2008), Fig. 2. That order has every sign of Table III, but the phase z2 for dimer 5 and z1 for
dimer 6, as in Table IV. With it only the four elements of Table III that have a phase would differ.
"""
import csv
import json

with open("result.json") as f:
    result = json.load(f)
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

runs = {"kagome_honeycomb": "honeycomb", "kagome_stripe": "stripe", "kagome_finite": "finite"}
# Lattice vectors (n1, n2) crossed by a hop with each phase. A star is the complex conjugate.
phases = {"1": (0, 0), "z1": (1, 0), "z2": (0, 1), "z1*": (-1, 0), "z2*": (0, -1), "z1*z2": (-1, 1)}

# Off-diagonal elements of M1 and M2 by row, column and lattice vector, counted from 1.
M = {"M1": {}, "M2": {}}
for i, j, shift, h in result["hopping"]:
    if i < j:
        M["M1"][i+1, j+1, tuple(shift)] = 4*h[1]
        M["M2"][i+1, j+1, tuple(shift)] = 32*h[2] - 16*h[1]

printed = {"M1": {}, "M2": {}}  # with z1 and z2 interchanged in M2
for row in reference:
    kind, *label = row["observable"].split("_")
    n = int(row["power"])
    if kind == "energy":
        calculated = sum(result[runs[row["model"]]][:n+1])
    elif kind == "bond":
        series = result[label[0]]
        calculated = sum(series[:n+1] if label[0] in "AD" else series[:n])
    elif kind == "gap":
        calculated = result["gap"][n]
    else:
        (i, j), (n1, n2) = map(int, label[0]), phases[label[1]]
        calculated = M[kind].get((i, j, (n1, n2)), 0)
        phase = (n2, n1) if kind == "M2" else (n1, n2)
        printed[kind][i, j, phase] = float(row["source"])
    residual = calculated - float(row["source"])
    row.update(actual=calculated, residual=residual,
               status="match" if abs(residual) <= float(row["tolerance"]) else "mismatch")

with open("comparison.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, reference[0])
    writer.writeheader()
    writer.writerows(reference)
print(sum(row["status"] == "match" for row in reference), "of", len(reference), "agree")

# Elements that are absent from a table are zero in it.
difference = max(abs(M[k].get(key, 0) - printed[k].get(key, 0))
                 for k in M for key in {*M[k], *printed[k]})
print(f"With z1 and z2 interchanged in Table IV, "
      f"the off-diagonal elements of M1 and M2 agree within {difference:.0e}")
