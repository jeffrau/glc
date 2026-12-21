"""Square-lattice spin-half Heisenberg antiferromagnet in units of J."""
import glc

cell = glc.unit_cell([1, 0], [0, 1])
cell.add_site([0, 0])
model = glc.model(cell, spin=0.5, field=[0, 0, 0])
model.add_exchange(glc.neighbours(cell), 1)

calc = glc.nlce(model, expansion=glc.sites(), order=4, temperatures=[1, 2, 4])
calc.add_observable("z", glc.spin("z"))
result = calc.run(threads=1)

energy = result.energy
heat = result.heat_capacity()
chi = result.susceptibility("z")
print("order     T/J            E/J             Cv          J*chi")
for n, energies, heats, responses in zip(result.orders, energy.values, heat.values, chi.values):
    for t, u, cv, x in zip(result.temperatures, energies, heats, responses):
        print(f"{n:5d} {t:7.3f} {u:14.9f} {cv:14.9f} {x:14.9f}")
