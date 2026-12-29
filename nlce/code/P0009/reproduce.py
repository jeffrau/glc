"""Khatami and Rigol, Phys. Rev. A 86, 023633 (2012), Figs. 1(b), 4 and 7.

Two species of hard-core bosons on the square lattice, σ = ↑ and ↓, Eq. (1) with t = 1,
    H = -t Σ_<ij>σ (b†_iσ b_jσ + h.c.) + U Σ_i n_i↑ n_i↓ - μ Σ_i (n_i↑ + n_i↓).
A hard-core boson is a spin 1/2 with b† = S⁺ and n = Sᶻ + 1/2. At one particle per site μ = U/2, and
    H = -2t Σ_<ij>σ (Sˣ_iσ Sˣ_jσ + Sʸ_iσ Sʸ_jσ) + U Σ_i Sᶻ_i↑ Sᶻ_i↓
up to a constant. Numerical linked cluster expansion for the heat capacity in all connected clusters
of up to eight sites for the thin curves and nine sites for the thick curves.
In Fig. 4 both observables use nine sites. The number sweep requires GLC 0.31.47 or later.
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
    T = sorted({float(row["temperature"]) for row in reference if row["model"] == str(U) and row["power"] == "8"})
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
def diagonal(values):
    return [[v if i == j else 0 for j in range(4)] for i, v in enumerate(values)]

operators = {"N": diagonal([0, 1, 1, 2])}
for label, bit in (("u", 1), ("d", 2)):
    lower = [[int(bool(j & bit) and i == j-bit) for j in range(4)] for i in range(4)]
    operators[label] = lower
    operators[label+"dag"] = [list(row) for row in zip(*lower)]

def occupation_model(U, mu, temperatures, measure_number, shifts=None):
    cell = glc.unit_cell([1, 0], [0, 1], coordinates="fractional")
    model = glc.model(cell)
    local_energy = [0, -mu, -mu, U-2*mu]
    a = model.add_local(diagonal(local_energy), operators, [0, 0])
    for shift in ([1, 0], [0, 1]):
        for label in ("u", "d"):
            model.add_product(a, label+"dag", a, label, shift, -1)
            model.add_product(a, label, a, label+"dag", shift, -1)

    # Diagonalize one charge sector at a time. The largest has 15,876 states.
    limits = {"nlce_plan_sectors": True, "nlce_sector_streaming": True,
              "max_local_workspace_bytes": 64 * 2**30}
    calc = glc.nlce(model, order=9, expansion=glc.sites(), temperatures=temperatures,
                    arithmetic="double", limits=limits)
    if measure_number:
        calc.add_observable("N", glc.operator(a, "N"))
    if shifts is not None:
        calc.set_charge_sweep("N", shifts)
    result = calc.run(threads=4)
    values = {"T": temperatures, "Cv": result.heat_capacity(per="cell").increments}
    if measure_number:
        values["N"] = result.expectation("N", per="cell").increments
        values["chi"] = result.susceptibility("N", per="cell").increments
    return values

for U in (2, 4, 6, 8):
    T = sorted({float(row["temperature"]) for row in reference if row["model"] == str(U)})
    data[f"nine_{U}"] = occupation_model(U, U/2, T, False)

# Fig. 7. Replacing ↓ particles by holes maps the repulsive model with
# -h (n↑ - n↓) at half filling to attraction -U with μ = -U/2 + h.
# At finite h, include β(1 + i/128) for two estimates of the number derivative.
for U in (8, 16):
    for h in (0, 0.5):
        name = f"U={U}, h={h}"
        points = {float(row["temperature"]) for row in reference if row["model"] == name}
        steps = [0] if h == 0 else [0, -1, 1, -2, 2, -3, 3, -4, 4, -6, 6, -8, 8]
        grid = {t/(1+i/128) for t in points for i in steps}
        if U == 8 and h == 0:
            grid.update(data["nine_8"]["T"])  # same heat in the repulsive representation
        data[name] = occupation_model(-U, -U/2+h, sorted(grid), h != 0)

# Fig. 4. N is conserved. Each sector at μ has the energy at μ₀ minus (μ−μ₀)N.
# Evaluate both n and ∂n/∂μ = β Var(N) per site at every chemical potential.
for U in (9, 14):
    name = f"U={U}, T=0.47"
    mu = sorted({float(row["x"]) for row in reference if row["model"] == name})
    data[name] = occupation_model(U, U/2, [0.47], True, [x-U/2 for x in mu])
    data[name]["mu"] = mu
    data[name]["center"] = U/2

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
