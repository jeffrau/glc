"""Honecker and Brenig, Phys. Rev. B 63, 144416 (2001), Eqs. (5), (7) and (8).

Spin-1/2 quadrumer chain, Eqs. (1) and (2),
    H = Σ_x [J' (S_4x+1 + S_4x+3)·(S_4x+2 + S_4x+4) + J2 S_4x+1·S_4x+3 + J1 S_4x+3·S_4x+5].
J' couples four spins in a square. J2 is one diagonal of the square, and J1 joins neighbouring
squares. Triplet energy of the chain in units of J', expanded in j1 = J1/J' and j2 = J2/J'
about isolated squares, through total degree five.
"""
import json
import glc

# With j1 = λ and j2 = tλ the coefficient of λⁿ is a polynomial of degree n in t. The power
# tᵏ belongs to j1ⁿ⁻ᵏ j2ᵏ, so six values of t separate all terms through degree five.
ratios = [-1, -0.5, 0, 0.5, 1, 1.5]

data = []
for t in ratios:
    cell = glc.unit_cell([1])
    # Sites 4x+1 to 4x+4. The paper's k counts squares, so all four get the same position.
    s1, s2, s3, s4 = [cell.add_site([0]) for _ in range(4)]
    model = glc.model(cell, spin=0.5)
    square = [model.add_exchange(a, b, [0], 1)
              for a, b in [(s1, s2), (s2, s3), (s3, s4), (s4, s1)]]
    if t:
        model.add_exchange(s1, s3, [0], t)
    model.add_exchange(s3, s1, [1], 1)

    # Only J' is unperturbed. The diagonal lies inside the block but is multiplied by λ too.
    calc = glc.local_product(model, blocks=[[s1, s2, s3, s4]], strong=square, order=5)
    calc.add_excitations()  # the lowest triplet of a square
    # The three triplet states are equivalent. Keep the hopping of the first.
    hopping = [[shift[0], [c.real for c in series]]
               for (i, j, shift), series in calc.run(threads=8).hopping.items() if i == j == 0]
    data.append({"j2/j1": t, "hopping": hopping})

with open("result.json", "w") as f:
    json.dump(data, f)
