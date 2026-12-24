"""Spin stiffness of the anisotropic Heisenberg model on the square lattice and a possible mechanism for pinning of the electronic liquid crystal direction in underdoped YBa2Cu3O6.45"""
import json

import glc

data = {}
cell = glc.unit_cell([1, 0], [0, 1])
a, b = cell.add_site([0, 0]), cell.add_site([0, 0])
axes = [[0, 0, 1], [0, 0, -1]]
# A large site-cluster allowance is needed for the two twist responses.
limits = dict(max_clusters=8_000_000, kernel_cache_bytes=1024**3)
for spin, order in [(0.5, 8), (1, 7)]:
    for ratio in [0.3, 0.5, 0.7, 0.9]:
        links = [("x", 1, [0, 0], [-1, -1]), ("y", ratio, [0, -1], [-1, 0])]
        model = glc.model(cell, spin=spin)
        for axis, j, left, right in links:
            model.add_exchange(a, b, left, j)
            model.add_exchange(a, b, right, j)
        for axis, j, left, right in links:
            # The current changes sign on reversal. The second derivative is even.
            forward = cell.bond(a, b, left)
            reverse = cell.bond(b, a, [-v for v in right])
            current = glc.bond_operator([forward, reverse], [[0, 0, j], [0, 0, 0], [-j, 0, 0]])
            contact = glc.bond_operator([forward, cell.bond(a, b, right)], [[-j, 0, 0], [0, 0, 0], [0, 0, -j]])
            calc = glc.ising(model, axes=axes, order=order, algorithm="sites", limits=limits)
            calc.add_static_response(current, kind="twist", contact=contact)
            data[f"square_{int(2*spin)}_{ratio}_rho_s{axis}_sites"] = calc.run(threads=14).to_dict()

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
