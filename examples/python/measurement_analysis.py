"""Analyze an alternating spin chain using the saved Cartesian components."""
import glc

cell = glc.unit_cell([1])
a = cell.add_site([0])
b = cell.add_site([.5])
m = glc.model(cell, spin=.5)
m.add_exchange(a, b, [0], 1.)
m.add_exchange(b, a, [1], .2)

# Antiferromagnetic maximum at q=1 in reciprocal units of the two-spin cell.
thermal = glc.high_temperature(m, order=5)
thermal.add_static_structure_factor(glc.cartesian_spins())
r = thermal.run()
print("Connected A-B correlations", r.connected_correlations(("Sz", a), ("Sz", b)))
print("Squared length series", r.correlation_length_squared("Sz", momentum=[1]))
print("Length at beta=0.3", r.correlation_length("Sz", momentum=[1], at=.3))
staggered = {("Sz", a): 1, ("Sz", b): -1}
print("Staggered variance", r.variance(staggered))
print("Thermal neutron weight", r.neutron_intensity([1]))

# Keep the two spins as physical sites and expand about the singlet dimers.
ground = glc.local_product(m, blocks=[[a, b]], order=3)
ground.add_two_particle()
ground.add_dynamical_structure_factor(glc.cartesian_moments())
r = ground.run()
q = [.7]
circular = {"M+": {"Mx": 1, "My": 1j}, "M-": {"Mx": 1, "My": -1j}}
print("Circular probes", r.spectrum([q], probes=circular)[0]["probes"])
for sector in ("one", "two"):
    print(sector, "integrated series", r.neutron_intensity(q, sector=sector))
print("One-particle groups", r.neutron_spectrum([q])[0]["groups"])
pair, = r.neutron_spectrum([q], sector="two", cutoff=6, mesh=32,
                           frequencies=[1.9, 2.0, 2.1], eta=.05)
print("Two-particle spectrum", list(zip(pair["frequencies"], pair["intensity"])))
