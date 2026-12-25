"""Parkinson, J. Phys.: Condens. Matter 16, S5233 (2004), Tables 1 and 2.

Open Heisenberg chain of N spins, Eq. (5),
    H = J Σ_k s_k·s_{k+1},  k = 1 ... N-1,  J = 1 (antiferromagnetic),  spins 1/2 and 1.
High-temperature series for the susceptibility and the specific heat of the infinite chain,
and of one open chain of N spins.
"""
import json
import glc

data = {}
# A cluster of l bonds has N-l places in the open chain if l ≤ N, and l ≤ n at order βⁿ. So one
# chain with N ≥ n is enough to separate the terms in N from the constant ones. The paper gives
# χT through β⁹ for spin 1/2 and through β⁸ for spin 1.
for S, N in [(0.5, 10), (1, 9)]:
    infinite = glc.model()
    infinite.add_spin(S)
    infinite.add_exchange(glc.neighbours(infinite.cell), 1)

    chain = glc.model()
    spins = [chain.add_spin(S) for _ in range(N)]
    for a, b in zip(spins, spins[1:]):
        chain.add_exchange(a, b, [0], 1)

    data[S] = {"N": N}
    for name, model in [("infinite", infinite), ("open", chain)]:
        # The order counts two powers of β that belong to the field: N+1 gives χT through β^(N-1).
        calc = glc.high_temperature(model, order=N+1, algorithm="abstract_graphs",
                                    arithmetic="rational")
        calc.add_observable("Sz", glc.spin("z"))
        result = calc.run()
        # Per spin for the infinite chain and for all N spins of the open one.
        chi = result.susceptibility("Sz", per="cell").coefficients
        C = result.heat_capacity(per="cell").coefficients
        data[S][name] = {"T chi": [float(c) for c in chi[1:]], "C": [float(c) for c in C]}

with open("result.json", "w") as f:
    json.dump(data, f)
