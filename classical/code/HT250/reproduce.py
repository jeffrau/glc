"""Roder, Adler and Janke, cond-mat/9905255 (1999), Tables 1 and 2. Random-bond Ising model.

Square lattice, Eqs. (1) and (2),
    H = -Σ_<ij> J_ij σ_i σ_j,  σ = ±1,
where each bond J_ij is J1 or J2 with equal probability, independently of all others.
High-temperature series in βJ1 for ln Z per site and the susceptibility, averaged over the bonds.

GLC needs a definite lattice, so the random bonds are replaced by one repeating pattern of J1 and
J2 that has the same averages.

What the pattern must do. Give a bond the sign ε = +1 if it is J1 and -1 if it is J2. Every power of
J_ij is then a constant plus another constant times ε, so the series contains only products of the
signs of different bonds. For random bonds each product averages to zero. The pattern has to do the
same, but only for bonds that occur together in one term. A term of order n is a connected graph
with n lines, in which at most two sites have an odd number of lines. Such a graph can be drawn in
one stroke, so its bonds lie on a walk of n steps.

How the pattern does it. It repeats after N = 1023 sites, and its signs come from a shift register,
a standard way to make a sequence of bits that looks random. A product of its signs, averaged over
the N positions, is exactly -1/N. On the uniform lattice with J1 on every bond the product is +1. So
    (N × pattern + 1 × uniform lattice)/(N + 1)
gives zero, as for random bonds. This fails only for bonds whose register states add to zero modulo
2. The test below shows that no walk of six steps has such bonds, so the average is exact through
order 6.
"""
import json
from itertools import product
import glc
import glc.experimental as ex

# Register states, with the recursion x¹⁰ = x³ + 1 modulo 2. A bond is J2 if the last bit is set.
N = 1023  # 2^10 - 1, the length of the register's sequence
state = [1]
while len(state) < N:
    x = state[-1] << 1
    state.append(x ^ 0b10000001001 if x >> 10 else x)

# Site (x, y) is number x + 5y modulo N. The bond to its right takes the state with the same
# number and the bond above it the state 107 places on. Both shifts were found by a search.
up, vertical = 5, 107

def number(x, y, direction):
    """Place in the sequence of the bond from (x, y) to the right (0) or upwards (1)."""
    return (x + up*y + vertical*direction) % N

# Test: along each walk of six steps no set of distinct bonds has states that add to zero.
for walk in product([(1, 0), (-1, 0), (0, 1), (0, -1)], repeat=6):
    x = y = 0
    bonds = set()
    for dx, dy in walk:
        bonds.add((min(x, x+dx), min(y, y+dy), abs(dy)))
        x, y = x + dx, y + dy
    sums = {0}
    for bond in bonds:
        s = state[number(*bond)]
        assert s not in sums
        sums |= {s ^ t for t in sums}

def expand(model, order):
    """Series for ln Z per site and T χ. The order counts two powers of β for the field."""
    calc = ex.renormalized_high_temperature(model, order=order, arithmetic="rational")
    calc.add_observable("spin", glc.spin("z"))
    result = calc.run(threads=8)
    return {"ln Z": [str(c) for c in result.log_partition().coefficients],
            "T chi": [str(c) for c in result.susceptibility("spin").coefficients[1:]]}

# J1 on every bond. This is also the case J2/J1 = 1, for which the paper goes to order 11.
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_ising())
model.add_exchange(glc.neighbours(cell), -1)
data = {"uniform": expand(model, 13)}

# The pattern for each ratio J2/J1, through order 6. Its cell is a row of N sites, and the
# cell above is displaced by five sites.
cell = glc.unit_cell([N, 0], [-up, 1])
sites = [cell.add_site([i, 0]) for i in range(N)]
for ratio in (2, 4, 10):
    model = glc.model(cell, spin=glc.classical_ising())
    for i in range(N):
        for direction, j in ((0, i + 1), (1, i + up)):
            J = ratio if state[number(i, 0, direction)] & 1 else 1
            model.add_exchange(sites[i], sites[j % N], [j // N, direction], -J)
    data[str(ratio)] = expand(model, 8)

with open("result.json", "w") as f:
    json.dump(data, f)
