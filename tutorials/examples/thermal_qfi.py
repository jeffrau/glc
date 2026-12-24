"""Estimate the entanglement depth of the Heisenberg chain from its thermal QFI."""
import glc

chain = glc.model()
a = chain.add_spin(0.5)
chain.add_exchange(a, a, [1], 1)

calc = glc.high_temperature(chain, order=16, algorithm="abstract_graphs")
calc.add_quantum_fisher_information({"z": glc.spin("z")})
r = calc.run(threads=1)
r.save("thermal-qfi.json")

f = r.qfi("z", momentum=[0.5])
assert max(map(abs, r.qfi("z").coefficients)) < 1e-13

reduced = f.shifted(-2)
for x in (2, 3, 4):
    table = reduced.pade_table(at=x, max_degree=8)
    for row in table["approximants"]:
        L, M = row["m"], row["n"]
        N = L + M + 2
        if N >= 14 and row.get("eligible"):
            print(x, N, f"[{L}/{M}]", f"{x**2 * row['value']:.3f}")
