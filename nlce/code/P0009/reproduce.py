"""Khatami and Rigol, Phys. Rev. A 86, 023633 (2012), Fig. 1(b), left inset.

Two species of hard-core bosons on the square lattice, σ = ↑ and ↓, Eq. (1) with t = 1,
    H = -t Σ_<ij>σ (b†_iσ b_jσ + h.c.) + U Σ_i n_i↑ n_i↓ - μ Σ_i (n_i↑ + n_i↓).
A hard-core boson is a spin 1/2 with b† = S⁺ and n = Sᶻ + 1/2. At one particle per site μ = U/2, and
    H = -2t Σ_<ij>σ (Sˣ_iσ Sˣ_jσ + Sʸ_iσ Sʸ_jσ) + U Σ_i Sᶻ_i↑ Sᶻ_i↓
up to a constant. Numerical linked cluster expansion for the heat capacity in all connected clusters
of up to eight sites for the thin curves and nine sites for the thick curves.
"""
import csv
import json
import glc

cell = glc.unit_cell([1, 0], [0, 1])
up, down = cell.add_site([0, 0]), cell.add_site([1/2, 1/2])  # both belong to lattice site (0, 0)

# Evaluate at the temperatures read from the figure.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

data = {}
for U in (2, 4, 6, 8):
    T = sorted({float(row["x"]) for row in reference if row["model"] == str(U) and row["power"] == "8"})
    model = glc.model(cell, spin=0.5)
    for spin in (up, down):
        for r in ([1, 0], [0, 1]):
            model.add_exchange(spin, spin, r, [[-2, 0, 0], [0, -2, 0], [0, 0, 0]])
    model.add_exchange(up, down, [0, 0], [[0, 0, 0], [0, 0, 0], [0, 0, U]])

    # Each cell is one lattice site. Double precision is enough here, and faster for 16 spins.
    calc = glc.nlce(model, expansion=glc.cells(), order=8, temperatures=T, arithmetic="double")
    result = calc.run(threads=8)
    # Contributions per lattice site of the clusters with 1, 2, ..., 8 sites.
    data[U] = {"T": T, "Cv": result.heat_capacity(per="cell").increments}

# Nine sites. Use one site with four states |0>, |↑>, |↓> and |↑↓>.
# The first eight increments can be checked against the two-spin representation.
occupation = [0, 1, 1, 2]

def diagonal(values):
    return [[v if i == j else 0 for j in range(4)] for i, v in enumerate(values)]

operators = {"N": diagonal(occupation)}
for label, bit in (("u", 1), ("d", 2)):
    lower = [[int(bool(j & bit) and i == j-bit) for j in range(4)] for i in range(4)]
    operators[label] = lower
    operators[label+"dag"] = [list(row) for row in zip(*lower)]

limits = {"nlce_plan_sectors": True, "nlce_sector_streaming": True,
          "max_local_workspace_bytes": 64 * 2**30}
for U in (2, 4, 6, 8):
    # The union also includes all temperatures of the thin line.
    T = sorted({float(row["x"]) for row in reference if row["model"] == str(U)})
    mu = U/2
    local_energy = [0, -mu, -mu, U-2*mu]
    cell = glc.unit_cell([1, 0], [0, 1], coordinates="fractional")
    model = glc.model(cell)
    a = model.add_local(diagonal(local_energy), operators, [0, 0])
    for shift in ([1, 0], [0, 1]):
        for label in ("u", "d"):
            model.add_product(a, label+"dag", a, label, shift, -1)
            model.add_product(a, label, a, label+"dag", shift, -1)

    calc = glc.nlce(model, order=9, expansion=glc.sites(), temperatures=T,
                    arithmetic="double", limits=limits)
    result = calc.run(threads=4)
    data[f"nine_{U}"] = {"T": T, "Cv": result.heat_capacity(per="cell").increments}

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
