"""Tsuboi, J. Phys. A 37, 1747 (2004). Integrable Heisenberg chains with spin S = 1, 3/2 and 2.

    H = J Σ_j Q(S_j·S_{j+1}) - 2h Σ_j Sᶻ_j,  Eq. (2.1) and below Eq. (2.7),
where Q is the polynomial of degree 2S in Eq. (2.2). It gives two neighbours with total spin l
the energy -2J (1/(l+1) + 1/(l+2) + ... + 1/(2S)). The paper writes s for 2S.
High-temperature series in J/T at h = 0, for log Z and the susceptibility to h.
"""
import json
from itertools import product
from math import sqrt
import glc

# Coefficients of S·S, (S·S)², ... in Q. Its constant term does not affect C or χ.
Q = {1: [1/2, -1/2],
     1.5: [-27/216, 8/216, 16/216],
     2: [234/432, 43/432, -10/432, -3/432]}
orders = {1: 8, 1.5: 7, 2: 6}

data = {}
for S in Q:
    states = range(int(2*S) + 1)  # Sᶻ = S, S-1, ..., -S
    # S·S = Z Z + U D + D U between two sites, with Z = Sᶻ, U = S⁺/√2 and D = S⁻/√2.
    Z = [[(S - a)*(a == b) for b in states] for a in states]
    U = [[sqrt(b*(2*S + 1 - b)/2)*(a + 1 == b) for b in states] for a in states]
    D = [list(row) for row in zip(*U)]

    # (S·S)ᵏ is the sum over all products of k factors Z, U or D on the first site. The second
    # site has the same product with U and D exchanged. "ZUD" names the matrix product Z U D.
    operators = {"Z": Z, "U": U, "D": D}
    terms = []
    for k, coefficient in enumerate(Q[S], 1):
        for word in map("".join, product("ZUD", repeat=k)):
            if k > 1:
                A, B = operators[word[:-1]], operators[word[-1]]
                operators[word] = [[sum(A[a][c]*B[c][b] for c in states) for b in states]
                                   for a in states]
            terms.append((word, word.translate(str.maketrans("UD", "DU")), coefficient))

    model = glc.model()  # a chain
    site = model.add_local([[0 for b in states] for a in states], operators)
    for left, right, coefficient in terms:
        model.add_product(site, left, site, right, [1], coefficient)

    # The response at spin 3/2 needs more than the default 8 GiB. Threads would share this limit.
    # At spin 2 large terms cancel in the sixth order, so quadruple precision is needed.
    calc = glc.high_temperature(model, order=orders[S], arithmetic="quad" if S == 2 else "floating",
                                limits={"max_local_workspace_bytes": 10*2**30})
    calc.add_observable("M", glc.operator(site, "Z", 2))  # h couples to 2Sᶻ
    result = calc.run(threads=1)
    data[S] = {"log_partition": result.log_partition(per="cell").coefficients,
               "susceptibility": result.susceptibility("M", per="cell").coefficients}

with open("result.json", "w") as f:
    json.dump(data, f)
