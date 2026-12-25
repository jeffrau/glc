"""Khatami and Rigol, Phys. Rev. A 86, 023633 (2012), Fig. 1(b), left inset.

Two species of hard-core bosons on the square lattice, σ = ↑ and ↓, Eq. (1) with t = 1,
    H = -t Σ_<ij>σ (b†_iσ b_jσ + h.c.) + U Σ_i n_i↑ n_i↓ - μ Σ_i (n_i↑ + n_i↓).
A hard-core boson is a spin 1/2 with b† = S⁺ and n = Sᶻ + 1/2. At one particle per site μ = U/2, and
    H = -2t Σ_<ij>σ (Sˣ_iσ Sˣ_jσ + Sʸ_iσ Sʸ_jσ) + U Σ_i Sᶻ_i↑ Sᶻ_i↓
up to a constant. Numerical linked cluster expansion for the heat capacity in all connected clusters
of up to eight lattice sites, which are the thin curves. The thick curves have nine.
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
    T = sorted({float(row["x"]) for row in reference if row["model"] == str(U)})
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

with open("result.json", "w") as f:
    json.dump(data, f)
