"""Spin-1/2 Heisenberg ladders, Tables I–IV. Set the leg coupling to one
except in the strong-rung series, where the rung coupling sets the energy unit.
"""
import json

import glc

data = {}
for legs, thermal, transverse, longitudinal in [(2, 14, 13, 16), (3, 13, 11, 12)]:
    # Table IV uses isotropic exchange on the legs and rungs.
    cell = glc.unit_cell([1, 0, 0], [0, legs+1, 0], [0, 0, 2*legs+1],
                         dimension=1, coordinates="fractional")
    for i in range(legs):
        cell.add_site([0, i/(legs+1), 0])
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), 1)
    # Four workers share each solve. Cache repeated thermal kernels and allow the high-order cluster list.
    limits = dict(max_clusters=7_000_000, kernel_cache_bytes=1024**3)
    calc = glc.high_temperature(model, order=thermal, symmetry=True, limits=limits)
    calc.add_observable("spin", glc.spin("z"))
    data[f"thermal{thermal}_{legs}_0"] = {f"dhf006_ladder_{legs}": calc.run(threads=4).to_dict()}

    # Tables I and II expand in transverse exchange about two ordered rungs.
    cell = glc.unit_cell([1])
    sites = [cell.add_site([0]) for _ in range(2*legs)]
    for rung in (-1, 1):
        signs = [(-1)**r * (-rung)**i for r in range(2) for i in range(legs)]
        axes = [[0, 0, s] for s in signs]
        model = glc.model(cell, spin=0.5)
        for i, site in enumerate(sites):
            model.add_exchange(site, sites[(i+legs) % (2*legs)], [i//legs], 1)
            if i % legs:
                model.add_exchange(sites[i-1], site, [0], rung)
        # The transverse probe needs a larger site-cluster allowance.
        limits = dict(max_clusters=8_000_000, kernel_cache_bytes=1024**3)
        calc = glc.ising(model, order=transverse, axes=axes, algorithm="sites", limits=limits)
        calc.add_static_response(glc.spin([-1, 0, 0]))
        key = f"ordered_ladder_{legs}_{rung}_chi_perp_sites"
        data[f"perp{transverse}_{legs}_{rung}"] = {key: calc.run(threads=4).to_dict()}

        # For negative two-leg rungs the complete field sweep stops at order 14.
        fields = [0, -1, 1, -2, 2, -3, 3, -4, 4]
        sweeps = [(16, [0]), (14, fields)] if (legs, rung) == (2, -1) else [(longitudinal, fields)]
        for order, probes in sweeps:
            label = "fields14" if order == 14 else "fields"
            rows = {}
            for j in probes:
                for site, sign in zip(sites, signs):
                    h = -j * sign / 4096
                    model.set_onsite(site, [[h, 0], [0, -h]])
                calc = glc.ising(model, order=order, axes=axes, algorithm="sites",
                                 limits=dict(max_clusters=1_500_000))
                calc.add_observable("spin", glc.spin("z", weights=signs))
                rows[f"{legs}_{rung}_{j}"] = calc.run(threads=4).to_dict()
            data[f"{label}_{legs}_{rung}"] = rows

# Table III and Eq. (14) expand about isolated singlet rungs.
cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0.5])
model = glc.model(cell, spin=0.5)
model.add_exchange(a, b, [0], 1)
for site in (a, b):
    model.add_exchange(site, site, [1], 1)
# Sparse triplet waves limit memory. Keep the local solver workspace allowance.
limits = dict(max_local_workspace_bytes=12 * 1024**3)
triplet = glc.local_product(model, order=8, blocks=[[a, b]], wave_storage="sparse", limits=limits)
triplet.add_excitations(momenta=[])
ground = glc.local_product(model, order=9, blocks=[[a, b]], limits=limits)
data["rung9"] = dict(rung_y0_5=triplet.run(threads=4).to_dict(), ground=ground.run(threads=4).to_dict())

with open("result.json", "w") as f:
    json.dump(data, f, indent=2, allow_nan=False)
