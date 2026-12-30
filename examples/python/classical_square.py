"""Zero-field square ferromagnet with classical unit spins and J = -1."""
import glc

components = 3  # 1 for Ising, 2 for planar spins, 3 for Heisenberg spins
cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=glc.classical_spin(components))
model.add_exchange(glc.neighbours(cell), -1)
calc = glc.high_temperature(model, order=6)
# The default sign lives along z. The xy plane and the sphere both contain x.
direction = "z" if components == 1 else "x"
calc.add_observable("s", glc.spin(direction))
result = calc.run(threads=1)

# Remove the leading beta and divide by the Curie constant 1/N.
chi = result.susceptibility("s")
print(result["algorithm"], result["classical"]["kernel"])
print("log Z per site", result.log_partition().coefficients)
print("N chi/beta through power", chi.order - 1,
      tuple(components * c for c in chi.coefficients[1:]))
