"""XXZ chain in a field. Compute bound pairs and continuum edges."""
import glc

m = glc.model(name="Ferromagnetic XXZ chain", field=[0, 0, 2])
a = m.add_spin(.5)
m.add_exchange(a, a, [1], [[-.5, 0, 0], [0, -.5, 0], [0, 0, -1]])

calc = glc.high_field(m, order=4)
calc.add_two_particle(momenta=[])
result = calc.run()
print("Order", result.order)
print("K/(2*pi)    lower edge    upper edge    bound energy")
for p in result.pair_spectrum([[i/16] for i in range(9)], at=1, cutoff=48):
    low, high = p["continuum"][0]
    bound = p.bound_states
    energy = f"{bound[0].energy:.8f}" if bound else "unresolved"
    print(f"{p['q'][0]:.4f}      {low:.8f}    {high:.8f}    {energy}")
