"""Zheng, Hamer, Singh, Trebst and Monien, Phys. Rev. B 63, 144411 (2001).

Alternating spin-1/2 chain with second-neighbour exchange, Eq. (2),
    H = J(1 + δ) Σ_i [S_2i·S_2i+1 + λ (S_2i·S_2i-1 + y S_i·S_i+2)],
expanded in λ about isolated dimers. Energies are in units of J(1 + δ). Bound and antibound
states of two triplets, and the edges of the two-triplet continuum, for
  "alternating"  y = 0, that is α = 0 (Table I and Eq. 11),
  "disorder"     y = 1/2, that is α = (1 - δ)/2, where the dimer state is exact (Table II).
"""
import json
from math import acos, pi
import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0])

def chain(y):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)
    model.add_exchange(b, a, [1], 1)  # λ
    if y:
        model.add_exchange(a, a, [1], y)  # λy
        model.add_exchange(b, b, [1], y)
    return model

def pairs(result, q, parity=None, order=None, cutoff=96):
    """Isolated two-triplet states at total momentum q, by total spin S, T or Q."""
    states = {}
    # Exchanging the two spin-1 states is even for total spin 0 and 2 and odd for total spin 1.
    for exchange in ("symmetric", "antisymmetric"):
        point, = result.pair_bound_series([[q]], cutoff=cutoff,
                                          relative_parity=parity,
                                          flavor_exchange=exchange, order=order)
        for pole in point.poles:
            states[{1: "S", 3: "T", 5: "Q"}[pole.multiplicity]] = pole.energy.coefficients
    return states

# The cell is a dimer, two spins long, so the paper's k is πq. At k = π/2 (q = 1/2) pairs at odd
# distance (states 1) and at even distance (states 2) do not mix.
# The main plot and the enlarged threshold region have different spacings.
singlet = {i/250 for i in range(251) if i not in (1, 2, 3, 4, 7, 8)} | {0.97}
magnetic = {i/250 for i in range(172, 251)} | {i/108 for i in range(77, 106)}
magnetic.update(i/1000 for i in range(980, 991))
magnetic.update(i/5000 for i in range(4973, 5001))
grid = {"alternating": {(7, x) for x in singlet} | {(11, x) for x in magnetic | {0.97}},
        "disorder": {(n, 1/n) for n in range(4, 12)}}
data = {"levels": []}
for name, y in [("alternating", 0), ("disorder", 1/2)]:
    calc = glc.local_product(chain(y), blocks=[[a, b]], order=11, wave_storage="sparse",
                             limits={"max_local_workspace_bytes": 16 << 30})
    calc.add_two_particle()
    result = calc.run(threads=8)
    states = {}
    for label, parity in [("1", "odd"), ("2", "even")]:
        # The extended second triplet on the alternating chain needs a longer interval.
        cutoff = 192 if y == 0 and parity == "even" else 96
        for spin, energy in pairs(result, 1/2, parity, cutoff=cutoff).items():
            states[f"{spin}{label}_half"] = energy
    if name == "disorder":
        for spin, energy in pairs(result, 0).items():
            states[f"{spin}1_0"] = energy
    else:
        # T1 and Q1 to third order, Eq. (11), at four values of k for its four cosines. For λ → 0
        # these states exist where cos 2k < -1/2, Eq. (12).
        dispersion = []
        for cos2k in [-1, -0.92, -0.84, -0.77]:
            q = acos(cos2k)/(2*pi)
            dispersion.append({"2k": 2*pi*q, **pairs(result, q, order=3)})
        data["dispersion"] = dispersion
        # One triplet at k = 0, π/4 and π/2, for the edges of the continuum.
        states["triplet"] = [result.branches([q])[0].energy.coefficients for q in (0, 1/4, 1/2)]
    data[name] = states

    # Solve the truncated Hamiltonian at finite coupling, distinct from its pole series.
    for n, x in sorted(grid[name]):
        q, coupling = (x/2, 1/4) if y == 0 else (1/2, 3/7)
        p, = result.pair_spectrum([[q]], solver="green", at=coupling, order=n,
                                  mesh=128 if y == 0 else 256, max_mesh=16384, tolerance=1e-10)
        if not p["mesh_converged"]:
            raise ArithmeticError((name, n, q))
        levels = [[s.multiplicity, s.energy] for s in p.poles]
        data["levels"].append([name, n, x, levels])


# One triplet for y = 1/2, to the order of Table II. Quadruple precision makes sure that rounding
# is not behind the small disagreements at high order.
calc = glc.local_product(chain(1/2), blocks=[[a, b]], order=19, arithmetic="quad")
calc.add_excitations()
result = calc.run(threads=8)
data["disorder"]["triplet"] = [result.branches([q])[0].energy.coefficients for q in (0, 1/4, 1/2)]

with open("result.json", "w") as f:
    json.dump(data, f)
