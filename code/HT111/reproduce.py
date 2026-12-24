"""FCC antiferromagnet with first and second neighbors. ACS supplement, pp. S4–S13."""
from concurrent.futures import ThreadPoolExecutor
import json
import glc

cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0])
cell.add_site([0, 0, 0])
first, second = glc.neighbours(cell), glc.neighbours(cell, shell=2)
data = {}
# Independent coupling directions separate all monomials of each homogeneous polynomial.
pairs = [(1, 0), (0, 1), (1, 1), (1, -1), (1, 2), (1, -2), (2, 1), (2, -1), (1, 3)]
with ThreadPoolExecutor(max_workers=7) as pool:
    jobs = {}
    for spin, order in [(0.5, 8), (1, 7), (1.5, 7), (2, 6), (2.5, 6)]:
        for j1, j2 in pairs[:order+1]:
            model = glc.model(cell, spin=spin)
            if j1:
                model.add_exchange(first, j1)
            if j2:
                model.add_exchange(second, j2)
            # The pure spin-half lattices reach higher orders. A χ coefficient costs one extra order.
            n = {(0.5, 1, 0): 9, (0.5, 0, 1): 11}.get((spin, j1, j2), order)
            # Both shells at order eight generate 3.48 million cluster orbits.
            calc = glc.high_temperature(model, order=n, symmetry=True,
                                        arithmetic="rational" if spin == 0.5 else None,
                                        limits=dict(max_clusters=5_000_000))
            calc.add_observable("z", glc.spin("z"))  # Uniform susceptibility per spin.
            jobs[f"{spin}:{j1}:{j2}"] = pool.submit(calc.run, threads=4)
    for name, job in jobs.items():
        data[name] = job.result().to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
