"""Capel, van Dongen and Siskens, Physica 76, 445 (1974) and van Dongen, Capel and Siskens,
Physica 79A, 617 (1975). They are Ch. I and II of van Dongen's thesis (Leiden, 1976), cited here.

Anisotropic spin-1/2 chain in a field along z,
    H = Σ_j (J1 Sˣ_j Sˣ_{j+1} + J2 Sʸ_j Sʸ_{j+1} + J3 Sᶻ_j Sᶻ_{j+1} - B Sᶻ_j).
High-temperature series per spin, with coefficients that are polynomials in the couplings:
    ln z at B = 0 through β⁹, Ch. II, Eq. (3.13), and its β¹¹ term, Eq. (3.14)
    χ_zz at B = 0 through β⁶, Ch. II, Eq. (4.14)
    χ_xx at J3 = 0 in a field B, through β⁶, Ch. I, Eq. (5.18)
"""
import json
import glc

cell = glc.unit_cell([1])
cell.add_site([0])

def chain(J1, J2, J3, B=0):
    model = glc.model(cell, spin=0.5, field=[0, 0, B])
    if J1 or J2 or J3:
        model.add_exchange(glc.neighbours(cell), [[J1, 0, 0], [0, J2, 0], [0, 0, J3]])
    return model

def susceptibility(model, axis):
    # The order counts two powers of β that belong to the field, so 7 gives χ through β⁶.
    calc = glc.high_temperature(model, order=7, arithmetic="rational")
    calc.add_observable("S", glc.spin(axis))
    return calc.run().susceptibility("S").coefficients_text

# Each coefficient is a homogeneous polynomial in three variables, of degree 11 at most for
# ln z and 5 for χ. Set the third variable to 1 and take all integers x, y with x + y up to
# the degree. That fixes every coefficient.
data = {"log_partition": {}, "susceptibility": {}, "transverse": {}}
for x in range(12):
    for y in range(12 - x):
        calc = glc.high_temperature(chain(x, y, 1), order=11, arithmetic="rational")
        data["log_partition"][f"{x},{y}"] = calc.run().log_partition().coefficients_text
for x in range(6):
    for y in range(6 - x):
        data["susceptibility"][f"{x},{y}"] = susceptibility(chain(x, y, 1), "z")
        # Ch. I uses S₋₁ = J1/2 and S₁ = J2/2 in place of J1 and J2.
        data["transverse"][f"{x},{y}"] = susceptibility(chain(2*x, 2*y, 0, B=1), "x")

with open("result.json", "w") as f:
    json.dump(data, f)
