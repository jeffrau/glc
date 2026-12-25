"""Schäfer, Hagymási, Singh, Gingras and Reuther, arXiv:2612.15644, Figs. 3(a), S1(a) and S3.

Spin-1/2 XXZ antiferromagnet on the pyrochlore lattice, Eq. (1),
    H = Σ_<ij> [J (Sˣ_i Sˣ_j + Sʸ_i Sʸ_j) + Jz Sᶻ_i Sᶻ_j],  J = 1.
Two numerical linked cluster expansions, for the energy per spin.
Tetrahedra  corner-sharing tetrahedra of the lattice, here through sixth order
Hexagons    the lattice is tiled by hexagons that share no site, and an order counts
            hexagons. Here through second order, and all clusters of three at T = 0.
"""
import csv
import json
import glc

# Evaluate at the temperatures read from the figures.
with open("reference.csv") as f:
    reference = list(csv.DictReader(f))

def temperatures(figure, expansion):
    return sorted({float(row["x"]) for row in reference
                   if row["model"] == figure and row["observable"] == expansion})

# Bond b of hexagon h joins its sites b and b + 1. Every tetrahedron of the lattice holds two
# such bonds on opposite edges, from two hexagons. Its other four edges couple the hexagons.
def hexagon_bond(h, b):
    return [6*h + b, 6*h + (b + 1) % 6]

def solve_hexagons(exchange, number, tetrahedra, **settings):
    """Energy of a cluster of hexagons. Each tetrahedron is given by its two hexagon bonds."""
    model = glc.model()
    spins = [model.add_spin(0.5) for _ in range(6*number)]
    bonds = [hexagon_bond(h, b) for h in range(number) for b in range(6)]
    bonds += [(i, j) for first, second in tetrahedra
              for i in hexagon_bond(*first) for j in hexagon_bond(*second)]
    for i, j in bonds:
        model.add_exchange(spins[i], spins[j], [0], exchange)
    calc = glc.nlce(model, expansion=glc.cells(), order=1, **settings)
    return calc.run(threads=8).energy_per_cell.at_order(1)

pair = [[(0, 0), (1, 0)]]
# Two hexagons coupled to the first one, at bonds that are d = 1, 2 or 3 steps apart.
triples = [[[(0, 0), (1, 0)], [(0, d), (2, 0)]] for d in (1, 2, 3)]

data = {}
for figure, Jz in [("f3a", 0), ("s1a", 0.011/0.0635)]:  # XX model and Ce2Zr2O7
    exchange = [[1, 0, 0], [0, 1, 0], [0, 0, Jz]]

    cell = glc.unit_cell([0, 1, 1], [1, 0, 1], [1, 1, 0], coordinates="fractional")
    sites = [cell.add_site(r) for r in ([0, 0, 0], [1/2, 0, 0], [0, 1/2, 0], [0, 0, 1/2])]
    model = glc.model(cell, spin=0.5)
    model.add_exchange(glc.neighbours(cell), exchange)
    # One tetrahedron lies inside a cell and one joins four cells.
    shifts = [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    tetrahedra = glc.units([sites, [site.at(shift) for site, shift in zip(sites, shifts)]])
    T = temperatures(figure, "tetra")
    calc = glc.nlce(model, expansion=tetrahedra, order=6, temperatures=T)
    # Energy per spin through each order. Order 0 is a single spin.
    energy = calc.run(threads=8).energy
    data[figure] = {"tetra": {"T": T, "E": [energy.at_order(n) for n in range(7)]}}

    T = temperatures(figure, "hexagon")
    data[figure]["hexagon"] = {"T": T, "one": solve_hexagons(exchange, 1, [], temperatures=T),
                               "two": solve_hexagons(exchange, 2, pair, temperatures=T)}

    # Ground-state energies of one hexagon, two hexagons and the three clusters of three.
    ground = [solve_hexagons(exchange, 1, [], ground_state=True),
              solve_hexagons(exchange, 2, pair, ground_state=True)]
    ground += [solve_hexagons(exchange, 3, triple, ground_state=True) for triple in triples]
    data[figure]["ground"] = [E[0] for E in ground]

with open("result.json", "w") as f:
    json.dump(data, f)
