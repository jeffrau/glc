"""Spin-half Heisenberg ferromagnets. Exchange −4 means J=2 and x=2β."""
import json
import glc

fcc = [[0,1,1], [1,0,1], [1,1,0]]
lattices = {
    "sc": ([[1,0,0], [0,1,0], [0,0,1]], 11),
    "bcc": ([[-1,1,1], [1,-1,1], [1,1,-1]], 10),
    "fcc": (fcc, 9),
    "diamond": (fcc, 13),
}
data = {}
for name,(vectors,order) in lattices.items():
    cell = glc.unit_cell(*vectors, coordinates="fractional")
    cell.add_site([0,0,0])
    if name == "diamond":
        cell.add_site([.25,.25,.25])
    bonds = glc.neighbours(cell)
    data[name] = []
    # Time reversal makes each log Z coefficient a polynomial in h².
    for h in range(order//2+1):
        model = glc.model(cell, spin=.5, field=[0,0,h])
        model.add_exchange(bonds,-4)
        # The high-order field grids require millions of cluster orbits.
        calc = glc.high_temperature(model, order=order, arithmetic="rational",
                                    symmetry=True, limits=dict(max_clusters=5_000_000))
        data[name].append(calc.run(threads=4).log_partition().coefficients_text)
    if name == "diamond":
        # Two spin insertions at order fourteen resolve one further linear term.
        model = glc.model(cell, spin=.5)
        model.add_exchange(bonds,-4)
        calc = glc.high_temperature(model, order=14, arithmetic="rational",
                                    symmetry=True, limits=dict(max_clusters=22_000_000))
        calc.add_observable("spin", glc.spin("z"))
        data["linear"] = calc.run(threads=4).susceptibility("spin").coefficients_text

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
