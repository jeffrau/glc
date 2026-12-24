"""Open XXZ intervals. Rotate alternate spins about x to make the initial Néel product uniform."""
import json
import glc

data = {}
for delta in [1, 4, 7, 10]:
    m = glc.model()
    a = m.add_spin(.5)
    nn = m.add_exchange(a, a, [1], [[1,0,0],[0,-1,0],[0,0,-delta]])
    nnn = m.add_exchange(a, a, [2], 0)
    calc = glc.diagonal_ensemble_nlce(m, initial=glc.spin_product([0,0,1]),
                                     energy_tolerance=5e-12, arithmetic="double", order=13, expansion=glc.rectangles(),
                                     limits={"max_local_workspace_bytes": 8053063680})
    calc.add_expectation("first",glc.bond_operator(nn.bond, [[0,0,0],[0,0,0],[0,0,-4]]))
    calc.add_expectation("second",glc.bond_operator(nnn.bond, [[0,0,0],[0,0,0],[0,0,4]]))
    r = calc.run(threads=1)
    data[str(delta)] = {k: [r.expectation(k).at_order(n)[0] for n in range(1,14)]
                        for k in ("first","second")}
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
