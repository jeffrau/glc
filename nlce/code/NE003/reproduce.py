"""Fig. 2. Pre-quench momentum distribution at half filling."""
import glc
import json

m = glc.model()
a = m.add_spin(.5)
bond = m.add_exchange(a, a, [1], [[-1,0,0],[0,-1,0],[0,0,2.5]])
calc = glc.nlce(m, expansion=glc.rectangles(), order=14, temperatures=[2],
                arithmetic="double", limits={"max_local_workspace_bytes": 4500000000})
# U(1) and spin inversion make the particle density matrix twice the XX correlator.
calc.add_static_structure_factor({"x": glc.spin("x")})
r = calc.run(threads=1)
# Keep every possible separation on a fourteen-site interval.
data = [r.connected_correlation("x","x",[j]).at_order(14)[0].real for j in range(14)]

# Conservation turns the diagonal-ensemble mean energy into an
# expectation of the final Hamiltonian in the initial Gibbs state.
# Every local field term has zero mean by global spin reversal.
temperatures = [j/10 for j in range(1,11)]
c = glc.nlce(m, expansion=glc.rectangles(), order=14, temperatures=temperatures,
             arithmetic="double", limits={"max_local_workspace_bytes": 4500000000})
c.add_expectation("K",glc.bond_operator(bond.bond,[[-2,0,0],[0,-2,0],[0,0,0]]))
c.add_expectation("U",glc.bond_operator(bond.bond,[[0,0,0],[0,0,0],[0,0,1]]))
s = c.run(threads=1)
data = {"xx":data, "T":temperatures, "K":s.expectation("K").increments,
        "U":s.expectation("U").increments, "energy":s.energy.increments}

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
