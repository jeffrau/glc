"""Rigol, Phys. Rev. Lett. 112, 170601 (2014), Figs. 2, 6 and 8, thermal equilibrium (GE).

Hard-core bosons on a chain, Eq. (3) of the Supplemental Material with t' = V' = 0,
    H = Σ_i [-t (b†_i b_{i+1} + h.c.) + V (n_i - 1/2)(n_{i+1} - 1/2)],  t = V = 1,
at half filling, μ = 0. With b† = S⁺ and n = Sᶻ + 1/2 this is the spin-1/2 chain
    H = Σ_i [-2t (Sˣ_i Sˣ_{i+1} + Sʸ_i Sʸ_{i+1}) + V Sᶻ_i Sᶻ_{i+1}].
Numerical linked cluster expansion in chains of up to l = 18 sites: the sum through l is the
result for l sites minus the result for l - 1 sites.
"""
import csv
import json
import glc

model = glc.model()
site = model.add_spin(0.5)
model.add_exchange(site, site, [1], [[-2, 0, 0], [0, -2, 0], [0, 0, 1]])

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    T = sorted({float(row["temperature"]) for row in csv.DictReader(f)})

# In one dimension the "rectangles" are the chains of neighbouring sites. GLC estimates 20 GB for
# the chain of 18 sites, above its default limit of 8 GiB.
calc = glc.nlce(model, expansion=glc.rectangles(), order=18, temperatures=T, arithmetic="double",
                limits={"max_local_workspace_bytes": 26 * 2**30})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=1)  # one thread, because the memory is divided among the threads

data = {"T": T}
for quantity, series in [("energy", result.energy), ("heat_capacity", result.heat_capacity()),
                         ("susceptibility", result.susceptibility("Sz"))]:
    data[quantity] = {l: series.at_order(l) for l in range(1, 19)}

with open("result.json", "w") as f:
    json.dump(data, f)
