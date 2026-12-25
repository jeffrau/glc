"""Singh and Oitmaa, Phys. Rev. B 85, 104406 (2012), Table I. Hyperkagome antiferromagnet.

    H = J Σ_<ij> S_i·S_j,  spin 1/2, nearest neighbours, J = 1.
High-temperature series in β = 1/T for log Z per spin through β¹³ and for T χ per spin
through β¹¹, with χ the uniform susceptibility of Sᶻ. The paper reaches β¹⁶.
"""
import json
import glc

# The hyperkagome lattice is the pyrochlore lattice without one spin of every tetrahedron.
# It has twelve spins in a cubic cell of side 1, each with four neighbours at √2/4.
cell = glc.unit_cell([1, 0, 0], [0, 1, 0], [0, 0, 1])
for position in [
        [-0.5, 0.0, 0.5], [-0.25, 0.75, 0.5], [-0.5, 0.75, 0.25],
        [-0.25, 0.25, 0.0], [-0.5, 0.25, 0.75], [-0.25, 0.5, 0.75],
        [-0.75, 0.5, 0.25], [0.0, 0.5, 0.5], [0.0, 0.25, 0.25],
        [-0.75, 0.75, 0.0], [0.0, 0.0, 0.0], [-0.75, 0.0, 0.75]]:
    cell.add_site(position)
model = glc.model(cell, spin=0.5)
model.add_exchange(glc.neighbours(cell), 1)

# The order counts two powers of β that belong to the field, so 13 gives T χ through β¹¹.
# There are millions of clusters, above the default limit of 100,000.
calc = glc.high_temperature(model, order=13, symmetry=True, arithmetic="rational",
                            limits={"max_clusters": 9_000_000})
calc.add_observable("Sz", glc.spin("z"))
result = calc.run(threads=8)

log_Z = result.log_partition()
data = {"log Z": [str(c) for c in log_Z.coefficients],  # fractions, without the constant ln 2
        "log Z at beta = 0": log_Z.to_numeric().coefficients[0],
        "T chi": [str(c) for c in result.susceptibility("Sz").coefficients[1:]]}
with open("result.json", "w") as f:
    json.dump(data, f)
