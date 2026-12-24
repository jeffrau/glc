import json
outputs = {}
"""CaV4O9 dimer energy and triplet dispersion, Eq. (10) and Table V of Zheng et al. (1997)."""
import json
import glc

cell = glc.unit_cell([2, 1, 0], [-1, 2, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
a, b, c, d = [cell.add_site(p) for p in ([0, 0], [1, 0], [1, 1], [0, 1])]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# The two bonds joining adjacent squares are the strong dimers. The square edges carry λ.
dimers = [[c, a.at([1, 0])], [d, b.at([0, 1])]]
energy = glc.local_product(model, blocks=dimers, order=9, symmetry=True)
calc = glc.local_product(model, blocks=dimers, order=7, symmetry=True)
calc.add_excitations()  # Save all hopping series for the two folded triplet branches.
data = {"energy": energy.run(threads=2).to_dict(), "triplet": calc.run(threads=2).to_dict()}
outputs["base"] = data

"""CaV4O9, Zheng et al., Tables III and IV. Plaquette gaps at γ = 0.5."""
import json
import glc

cell = glc.unit_cell([2, 1, 0], [-1, 2, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
square = [cell.add_site(p) for p in ([0, 0], [1, 0], [1, 1], [0, 1])]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
model.add_exchange(glc.neighbours(cell, shell=2), 0.5)

# Only exchange between squares carries λ. Store nonzero wave amplitudes.
calc = glc.local_product(model, blocks=[square], order=6, symmetry=True, wave_storage="sparse")
# Keep the complete triplet and singlet together. Their unperturbed gaps coincide.
calc.add_excitations(levels=[[1, 2, 3, 4]])
result = calc.run(threads=16)
outputs["crossing"] = {'0.5': result.to_dict()}

"""CaV4O9 plaquette gaps, Tables III and IV of Zheng et al. (1997)."""
import json
import glc

# A four-spin square and its translations form the one-fifth-depleted lattice.
cell = glc.unit_cell([2, 1, 0], [-1, 2, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
square = [cell.add_site(p) for p in ([0, 0], [1, 0], [1, 1], [0, 1])]
first, second = glc.neighbours(cell), glc.neighbours(cell, shell=2)

data = {}
for gamma in (0.1, 0.3, 0.5, 0.7, 0.9):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(first, 1)
    model.add_exchange(second, gamma)
    # Only bonds between squares carry the expansion parameter λ.
    calc = glc.local_product(model, blocks=[square], order=5, symmetry=True,
                             wave_storage="sparse")  # Store nonzero wave amplitudes.
    # Retain both multiplets through the crossing at γ=0.5.
    # At 0.9 only the lowest singlet is tabulated. Its gap is 0.2 in the decoupled limit.
    levels = [1] if gamma == 0.9 else [1, 2, 3, 4]
    calc.add_excitations(levels=[levels])
    data[str(gamma)] = calc.run(threads=8).to_dict()

outputs["plaquette"] = data

"""CaV4O9, Zheng et al., Table IV. Singlet gap at γ = 0.9."""
import json
import glc

cell = glc.unit_cell([2, 1, 0], [-1, 2, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
square = [cell.add_site(p) for p in ([0, 0], [1, 0], [1, 1], [0, 1])]
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)
model.add_exchange(glc.neighbours(cell, shell=2), 0.9)

# Only exchange between squares carries λ. Store nonzero wave amplitudes.
calc = glc.local_product(model, blocks=[square], order=6, symmetry=True, wave_storage="sparse")
# The lowest singlet starts at 2(1−γ) = 0.2. Only this level enters Table IV.
calc.add_excitations(levels=[[1]])
result = calc.run(threads=12)
outputs["singlet06"] = result.to_dict()

"""CaV4O9 uniform susceptibility, Tables I and II of Zheng et al. (1997)."""
from concurrent.futures import ThreadPoolExecutor
import json
import glc

# A square and its translations form the one-fifth-depleted lattice.
cell = glc.unit_cell([2, 1, 0], [-1, 2, 0], [0, 0, 3], dimension=2, coordinates="cartesian")
for p in ([0, 0], [1, 0], [1, 1], [0, 1]):
    cell.add_site(p)
first, second = glc.neighbours(cell), glc.neighbours(cell, shell=2)

inside = [bond for bond in first if not any(bond.shift)]
between = [bond for bond in first if any(bond.shift)]

# Each coefficient of β^(m+1) is homogeneous of degree m in the two exchanges.
# Use m+1 directions for the fit and another direction to test it.
pairs = [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (1, -2),
         (2, 1), (2, -1), (1, 3), (1, -3), (3, 1), (3, -1)]
jobs = {}
with ThreadPoolExecutor(max_workers=4) as pool:
    for table, bonds, degree in [("I", (inside, between), 10), ("II", (first, second), 7)]:
        for a, b in pairs[:degree+2]:
            model = glc.model(cell, spin=0.5)
            if a:
                model.add_exchange(bonds[0], a)
            if b:
                model.add_exchange(bonds[1], b)
            # The axes reach the final printed orders. χ uses one extra thermal order.
            m = (14 if table == "I" else 10) if a*b == 0 else degree
            # Both shells at thermal order nine need 812,715 symmetry orbits.
            calc = glc.high_temperature(model, order=m+2, symmetry=True, arithmetic="rational",
                                        limits=dict(max_clusters=1_000_000))
            calc.add_observable("z", glc.spin("z"))
            jobs[f"{table}:{a}:{b}"] = pool.submit(calc.run, threads=5)

data = {key: job.result().to_dict() for key, job in jobs.items()}
outputs["thermal"] = data

with open("result.json", "w") as f:
    json.dump(outputs, f, allow_nan=False)
