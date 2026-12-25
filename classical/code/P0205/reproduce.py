"""McKenzie, Can. J. Phys. 57, 1239 (1979), Tables 2–8.

Ising model in a magnetic field on seven lattices,
    Z = Σ exp(βJ Σ_<ij> σ_i σ_j + βmH Σ_i σ_i),  σ = ±1.
High-temperature series for ln Z per site, in powers of both βJ and βmH.
"""
import json
from math import sqrt
import glc
import glc.experimental as ex

def ln_Z(model, order):
    """Series in βJ for ∂ᵐ(ln Z)/∂(βmH)ᵐ in zero field, with m = 0, 2, 4, ...
    The order is the highest total power of βJ and βmH."""
    # Only even powers of the field occur.
    # The square, simple cubic and triangular lattices have more clusters than the
    # default limit of 100,000.
    calc = ex.renormalized_high_temperature(model, order=order, field_order=order - order % 2,
                                            arithmetic="rational",
                                            limits={"max_clusters": 9_000_000})
    calc.add_observable("σ", glc.spin("z"))
    result = calc.run(threads=8)
    series = {0: [str(c) for c in result.log_partition().coefficients]}
    for m in range(2, order+1, 2):
        # GLC's series starts with m powers of 1/T for the field.
        series[m] = [str(c) for c in result.field_derivative("σ", m).coefficients[m:]]
    return series

# Lattice vectors, sites, and the order.
lattices = {
    "triangular": ([[1, 0], [1/2, sqrt(3)/2]], [[0, 0]], 19),
    "square": ([[1, 0], [0, 1]], [[0, 0]], 24),
    "fcc": ([[0, 1, 1], [1, 0, 1], [1, 1, 0]], [[0, 0, 0]], 16),
    "bcc": ([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], [[0, 0, 0]], 20),
    "simple cubic": ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 0]], 22),
    "diamond": ([[0, 2, 2], [2, 0, 2], [2, 2, 0]], [[0, 0, 0], [1, 1, 1]], 16),
}
data = {}
for name, (vectors, sites, order) in lattices.items():
    cell = glc.unit_cell(*vectors)
    for position in sites:
        cell.add_site(position)
    model = glc.model(cell, spin=glc.classical_ising())
    model.add_exchange(glc.neighbours(cell), -1)
    data[name] = ln_Z(model, order)

# Simple cubic lattice in four dimensions. GLC lattices have up to three dimensions, so
# (x, y, z, w) is placed at (x + 29w, y, z). A bond changes x or w by one. Two different
# sites with the same position are at least 30 bonds apart, too far to matter at this order.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
site = cell.add_site([0, 0, 0])
model = glc.model(cell, spin=glc.classical_ising())
for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [29, 0, 0]):
    model.add_exchange(site, site, axis, -1)
data["hypercubic"] = ln_Z(model, 18)

with open("result.json", "w") as f:
    json.dump(data, f)
