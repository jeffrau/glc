"""Tsuboi and Shiroishi, J. Phys. A 38, L363 (2005). Emptiness formation probability of the XXX chain.

Eq. (1) at zero field in terms of spin 1/2 is
    H = 4J Σ_j S_j·S_{j+1}.
P(3) is the probability that three neighbouring spins all point up. This script gives the averages
it consists of as series in 4J/T through power 21, in exact fractions. The paper goes to power 42.
"""
import json
import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
first = cell.bond(a, a, [1])
second = cell.bond(a, a, [2])

model = glc.model(cell, spin=0.5)
model.add_exchange(first, 1)  # The unit of energy is 4J.
# A pair can only be measured on a bond of the model, so the second neighbours get a zero exchange.
model.add_exchange(second, 0)

# Eq. (2) is P(3) = <(1/2 + Sᶻ_1)(1/2 + Sᶻ_2)(1/2 + Sᶻ_3)>. Without a field, products of an odd
# number of spins average to zero, and P(3) = 1/8 + <Sᶻ_1 Sᶻ_2> + <Sᶻ_1 Sᶻ_3>/2.
# The energy per spin is <S_1·S_2> = 3 <Sᶻ_1 Sᶻ_2>. The other average is measured directly and
# stops one order before log Z.
calc = glc.high_temperature(model, order=22, arithmetic="rational")
calc.add_observable("S1 S3", glc.bond_operator([second], [[0, 0, 0], [0, 0, 0], [0, 0, 1]]))
result = calc.run(threads=8)

with open("result.json", "w") as f:
    json.dump({"energy": result.energy.coefficients_text,
               "S1 S3": result.expectation("S1 S3").coefficients_text}, f)
