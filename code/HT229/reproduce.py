"""Canosa, Rossignoli and Matera, Phys. Rev. B 81, 054415 (2010). Spin-1/2 XY dimer chain in an
alternating field.

    H = Σ_i [ bᵒ sᶻ_{2i-1} + bᵉ sᶻ_{2i} - Σ_{μ=x,y} (vᵒ_μ s^μ_{2i-1} s^μ_{2i} + vᵉ_μ s^μ_{2i} s^μ_{2i+1}) ],
Eq. (12), with vᵉ = α vᵒ and v_y = χ v_x. Here α = 3/4, χ = 1/2 and bᵒ/bᵉ = 3. In a strong field the
ground state has every spin down, apart from corrections in powers of t = vᵒ_x/b with
b = (bᵒ + bᵉ)/2. Magnetizations and two-spin correlations through second order.
"""
import json
import glc

alpha, chi = 3/4, 1/2
b_odd, b_even = 3/2, 1/2  # b = 1

model = glc.model()
odd = model.add_spin(0.5, [0], field=[0, 0, -b_odd])  # GLC has -field·S
even = model.add_spin(0.5, [0.5], field=[0, 0, -b_even])

def xy(v):
    return [[-v, 0, 0], [0, -chi*v, 0], [0, 0, 0]]

# Pairs of spins, numbered as in the paper. Spins 1 and 2 share a dimer. With vᵒ_x = 1 the
# expansion in the exchange is the expansion in t. Spins 1 and 3, and 2 and 4, are not coupled,
# but GLC measures a pair only if the model has an exchange for it, here zero.
exchanges = {"12": model.add_exchange(odd, even, [0], xy(1)),
             "23": model.add_exchange(even, odd, [1], xy(alpha)),
             "13": model.add_exchange(odd, odd, [1], xy(0)),
             "24": model.add_exchange(even, even, [1], xy(0))}

observables = {"odd": glc.spin("z", site=odd), "even": glc.spin("z", site=even)}
for pair, exchange in exchanges.items():
    observables["xx-yy " + pair] = glc.bond_operator([exchange.bond], [[1, 0, 0], [0, -1, 0], [0, 0, 0]])
    observables["zz " + pair] = glc.bond_operator([exchange.bond], [[0, 0, 0], [0, 0, 0], [0, 0, 1]])

data = {}
for name, observable in observables.items():
    calc = glc.local_product(model, order=2)
    calc.add_observable(name, observable)
    data[name] = calc.run().expectation(name, per="cell").coefficients

with open("result.json", "w") as f:
    json.dump(data, f)
