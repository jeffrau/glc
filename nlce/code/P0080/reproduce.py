"""Abdelshafy and Rigol, Phys. Rev. E 109, 054127 (2024), Figs. 4-8, 10 and 11.

Spin-1/2 models on the square lattice with random nearest-neighbour bonds, Eqs. (1) and (2),
    Ising       H = Σ_<ij> J_ij Sᶻ_i Sᶻ_j,
    Heisenberg  H = Σ_<ij> J_ij S_i·S_j.
Each J_ij is ±1 with equal probability (Figs. 4 and 5) or uniform in an interval (the others).
Numerical linked cluster expansions. The cluster quantities are averaged over the bonds before
the subclusters are subtracted. GLC solves each open cluster for one choice of bonds at a time.

An expansion is named by its building block and its order, the number of blocks:
    L   L's, each a site (its centre) with its bonds to the right and up. Every L after the
        first has its centre at the end of a bond of another L.
    U   L's that share any site. Here and in L an L whose three sites are present is included.
    Sq  squares that share corners
    S   sites, with all bonds between them
    R   rectangles, ordered by their number of sites
"""
import csv
import json
from itertools import product
import numpy as np
import glc

def rectangle(width, height):
    bonds = []
    for y in range(height):
        row = range(width*y, width*(y + 1))
        bonds += [(site, site + 1) for site in row[:-1]]
        if y < height - 1:
            bonds += [(site, site + width) for site in row]
    return bonds

# Ising model. Without a field the energies of two clusters that share a single site add up.
# So do the heat capacities and the entropies relative to N ln 2. Every cluster then splits
# into blocks that cannot be cut at one site. The numbers in the drawings label the sites.
blocks = {
    "bond": [(0, 1)],
    "square": rectangle(2, 2),
    # 1 3
    # 4 5
    # 0 2
    "domino": [(0, 2), (0, 4), (2, 5), (4, 1), (1, 3), (4, 5), (3, 5)],
    # 4 6 1
    # 5 7 3
    # 0 2
    "corner": [(0, 2), (0, 5), (2, 7), (5, 4), (1, 3), (1, 6), (3, 7), (5, 7), (6, 4), (6, 7)],
    #    5  7
    # 3 10 11 6
    # 1  8  9 4
    #    0  2
    "ring": [(0, 2), (0, 8), (2, 9), (8, 1), (8, 10), (1, 3), (9, 4), (9, 11), (10, 5), (4, 6),
             (5, 7), (8, 9), (3, 10), (10, 11), (6, 11), (7, 11)],
    # 1 3
    # 7 9 5
    # 6 8 4
    # 0 2
    "T": [(0, 2), (0, 6), (2, 8), (6, 7), (1, 3), (1, 7), (3, 9), (8, 4), (9, 5), (6, 8), (7, 9),
          (8, 9), (4, 5)],
    # 4 5 2
    # 8 9 3
    # 6 7
    # 0 1
    "hook": [(0, 1), (0, 6), (1, 7), (6, 8), (7, 9), (2, 3), (2, 5), (3, 9), (5, 4), (6, 7),
             (5, 9), (9, 8), (4, 8)]}
sizes = [(2, 2), (2, 3), (2, 4), (3, 3), (2, 5), (2, 6), (3, 4), (2, 7), (3, 5)]
blocks |= {f"{a}x{b}": rectangle(a, b) for a, b in sizes}

# The sum through each order, per site. After all subtractions these blocks are left, each with
# the given factor. The factors follow from listing all clusters on the lattice. For example, S5
# has two bonds and one square per site. The square enters without its four bonds, which gives
# 2 E(bond) + [E(square) - 4 E(bond)].
sums = {
    "L4": {"bond": -2, "square": 1},
    "L5": {"square": -3, "domino": 2},
    "L6": {"square": -2, "corner": 1},
    "L7": {"square": 2, "domino": -8, "corner": 3, "2x4": 2},
    "L8": {"square": 1, "domino": 2, "corner": -6, "2x4": -2, "T": 2, "hook": 2, "3x3": 1},
    "U6": {"square": -2, "corner": 1},
    "U7": {"square": 3, "domino": -10, "corner": 4, "2x4": 2},
    "S5": {"bond": -2, "square": 1},
    "S6": {"square": -3, "domino": 2},
    "S7": {"square": -3, "domino": 2},
    # There is one square for two sites, and one ring for two sites, without its four squares.
    "Sq3": {"square": 1/2},
    "Sq4": {"square": 1/2 - 4/2, "ring": 1/2},
    "Sq5": {"square": 1/2 - 4/2, "ring": 1/2}}
# An a × b rectangle contains (a-k+1)(b-l+1) rectangles k × l. The weights therefore are second
# differences, W(a,b) = Σ_kl c_k c_l E(a-k, b-l) with c = (1, -2, 1). The chains cancel here.
c = [1, -2, 1]
for n in (13, 14, 15):
    sums[f"R{n}"] = {f"{a}x{b}": (1 if a == b else 2) * sum(
        c[k]*c[l] for k, l in product(range(3), repeat=2) if (a + k)*(b + l) <= n)
        for a, b in sizes if a*b <= n}

# Heisenberg model, one to three squares that share corners.
def squares(*corners):
    """The square 0-1-2-3 with another square attached at each of the given sites."""
    bonds, n = [(0, 1), (1, 2), (2, 3), (3, 0)], 4
    for site in corners:
        bonds += [(site, n), (n, n + 1), (n + 1, n + 2), (n + 2, site)]
        n += 3
    return bonds

blocks |= {"one": squares(), "two": squares(0), "straight": squares(0, 2), "bent": squares(0, 1)}
sums["Heisenberg Sq3"] = {"one": 1.5, "two": -5, "straight": 1, "bent": 2}

def thermal(bonds, J, T, ising):
    """Energy, entropy relative to N ln 2 and heat capacity of one cluster at temperatures T."""
    model = glc.model()
    spins = [model.add_spin(0.5) for _ in range(max(map(max, bonds)) + 1)]
    for (i, j), J_ij in zip(bonds, J):
        exchange = [[0, 0, 0], [0, 0, 0], [0, 0, J_ij]] if ising else J_ij
        model.add_exchange(spins[i], spins[j], [0], exchange)
    calc = glc.nlce(model, expansion=glc.cells(), order=1, temperatures=T, arithmetic="double")
    result = calc.run()
    return np.array([result.energy_per_cell.at_order(1),
                     np.array(result.entropy(per="cell").at_order(1)) - len(spins)*np.log(2),
                     result.heat_capacity(per="cell").at_order(1)])

def add_up(order, mean):
    """The sum through one order from the averages of the blocks."""
    return sum(factor*mean[name] for name, factor in sums[order].items()).tolist()

# Evaluate at the temperatures read from the figures.
def temperatures(file, column, **selection):
    with open(file) as f:
        return sorted({float(row[column]) for row in csv.DictReader(f)
                       if all(row[key] == value for key, value in selection.items())})

data = {}

# Fig. 4. Ising model with J_ij = ±1. Flipping spins changes the signs of the bonds, so that all
# bonds of a tree that reaches every site can be made positive. Average over the others.
def closes_loop(bonds):
    """For each bond, if it closes a loop with the ones before it."""
    connected = {site: {site} for bond in bonds for site in bond}
    for i, j in bonds:
        yield connected[i] is connected[j]
        union = connected[i] | connected[j]
        connected |= {site: union for site in union}

T = temperatures("reference.csv", "x", observable="ising")
orders = ["L7", "L8", "U6", "U7", "Sq4", "Sq5", "R14", "R15"]
mean = {}
for name in {name for order in orders for name in sums[order]}:
    signs = product(*[(-1, 1) if loop else (1,) for loop in closes_loop(blocks[name])])
    mean[name] = np.mean([thermal(blocks[name], J, T, ising=True) for J in signs], axis=0)
data["Fig. 4"] = {"T": T, "E": {order: add_up(order, mean)[0] for order in orders}}

# Fig. 5. Heisenberg model with J_ij = ±1, averaged over all choices of the signs.
T = temperatures("reference.csv", "x", observable="entropy")
mean = {}
for name in sums["Heisenberg Sq3"]:
    signs = product((-1, 1), repeat=len(blocks[name]))
    mean[name] = np.mean([thermal(blocks[name], J, T, ising=False) for J in signs], axis=0)
data["Fig. 5"] = {"T": T, "S - ln 2": add_up("Heisenberg Sq3", mean)[1]}

# Bonds uniform between two limits. The averages use 256 points of a Sobol sequence, which fill
# the space of up to 22 bonds more evenly than random numbers. All points are the sums, bit by
# bit without carry, of some of these eight.
directions = [
    [128]*22,
    [64, 192, 192, 192, 64, 64, 192, 64, 64, 64, 64, 64, 192, 192, 64, 192, 64, 192, 64, 192,
     192, 64],
    [32, 160, 96, 32, 32, 96, 160, 160, 160, 224, 160, 32, 160, 96, 32, 32, 32, 32, 160, 224,
     224, 96],
    [16, 240, 144, 80, 176, 48, 208, 80, 80, 176, 16, 48, 80, 144, 240, 208, 240, 240, 80, 176,
     208, 208],
    [8, 136, 232, 248, 248, 200, 88, 136, 40, 152, 8, 88, 248, 56, 168, 216, 56, 104, 152, 184,
     104, 56],
    [4, 204, 92, 116, 220, 36, 148, 36, 212, 148, 108, 172, 140, 196, 84, 196, 20, 100, 244, 60,
     60, 140],
    [2, 170, 142, 162, 122, 86, 62, 18, 106, 138, 158, 150, 226, 66, 154, 70, 246, 54, 174, 206,
     138, 126],
    [1, 255, 197, 147, 157, 251, 227, 45, 113, 91, 35, 43, 51, 163, 157, 133, 103, 109, 187, 65,
     81, 113]]
points = np.zeros((1, 22), dtype=int)
for direction in directions:
    points = np.concatenate([points, points ^ direction])

# Ensemble, limits of J_ij, number of bonds, random seed and orders.
ensembles = {
    "I": ("Ising", -1, 1, 16, 61331, ["L4", "L5", "L6", "S5", "S6", "S7", "Sq3", "Sq4", "Sq5"]),
    "IR": ("Ising", -1, 1, 22, 63100, ["R13", "R14", "R15"]),             # Figs. 6 and 7
    "H": ("Heisenberg", -1, 1, 16, 61332, ["Heisenberg Sq3"]),            # Fig. 8
    "IA": ("Ising", -0.5, 2.5, 16, 61333, ["L5", "L6", "Sq4", "Sq5"]),    # Fig. 10
    "IAR": ("Ising", -0.5, 2.5, 22, 63101, ["R14", "R15"]),               # Fig. 10
    "HA": ("Heisenberg", 0, 2, 16, 61334, ["Heisenberg Sq3"])}            # Fig. 11
for key, (model, low, high, dimension, seed, orders) in ensembles.items():
    T = temperatures("uniform.csv", "temperature", model=key)
    data[key] = {"T": T, **{order: [] for order in orders}}
    # The spread of 16 independent repetitions gives the statistical error.
    for repetition in range(16):
        rng = np.random.default_rng([seed, repetition])
        # Shift all points by the same random amount for each bond.
        shift = rng.integers(256, size=dimension)
        u = ((points[:, :dimension] ^ shift) + rng.random(dimension))/256
        J = low + (high - low)*u
        # All blocks and temperatures use the same numbers, so that much of the noise cancels.
        mean = {name: np.mean([thermal(blocks[name], bonds, T, model == "Ising") for bonds in J],
                              axis=0)
                for name in {name for order in orders for name in sums[order]}}
        for order in orders:
            data[key][order].append(add_up(order, mean))

# Fig. 6. The authors draw bonds independently for each topologically distinct cluster. The
# variance of the Ising energy of all these clusters at T = 1 gives the noise of their sums.
with open("graphs.json") as f:
    graphs = json.load(f)["graphs"]
data["variance"] = {}
for i, (name, bonds) in enumerate(graphs.items()):
    draws = np.random.default_rng(25648 + i).uniform(-1, 1, (256, len(bonds)))
    energies = [thermal(bonds, J, [1], ising=True)[0, 0] for J in draws]
    data["variance"][name] = np.var(energies, ddof=1)

with open("result.json", "w") as f:
    json.dump(data, f)
