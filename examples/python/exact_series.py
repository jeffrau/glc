"""Square Néel excitations and the XX-chain heat capacity."""

from fractions import Fraction
import glc

if not glc.has_exact:
    raise SystemExit("Build the Python interface with -DGLC_WITH_EXACT=ON")

square = glc.load_example("neel_square_sites", arithmetic="rational")
result = glc.run(square, order=6, threads=1, symmetry=glc.has_spglib)
energy = result.energy
moment = result.series("observable_per_site")
assert energy.coefficients[4] == Fraction(1, 1080)
print("Energy per spin", energy.coefficients)
print("Staggered moment per spin", moment.coefficients)

# Reciprocal coordinates of the two-site magnetic cell.
boundary = result.band_series([Fraction(1, 2), Fraction(1, 2), 0])
assert boundary.coefficients[4] == Fraction(-43, 432)
print("Dispersion at (pi, 0)", boundary.coefficients)
print("Numerical bands at a general momentum", result.spectrum([[0.17, 0.23]], at=0.5))

xx = glc.load_example("heisenberg_chain", arithmetic="rational")
del xx["observable"]
xx["model"]["name"] = "XX chain, J=2"
xx["model"]["bonds"][0]["J"] = [[2, 0, 0], [0, 2, 0], [0, 0, 0]]
xx["limits"] = {"max_states": 2**17}
result = glc.run(xx, order=32)
cv = result.heat_capacity()
print("Order 32 heat capacity", cv.coefficients[32])
print(
    "Numerical entropy at beta=0",
    result.entropy().to_numeric().coefficients[0],
)
