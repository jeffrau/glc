import glc, json
from math import cos, sin, pi

result = {}
for k in [2, 3, 4, 6]:
    m = glc.model()
    a = m.add_spin(.5)
    nn = m.add_exchange(a, a, [1], [[1,0,0],[0,1,0],[0,0,2]])
    nnn = m.add_exchange(a, a, [2], 0)
    angle = pi / (2*k)
    ket = [cos(angle), 1j*sin(angle)]
    initial = glc.product_state([ket])
    c = glc.diagonal_ensemble_nlce(m, initial=initial, order=13, expansion=glc.rectangles(),
            arithmetic="double", energy_tolerance=5e-12,
            limits={"max_local_workspace_bytes":8000000000})
    for j, bond in enumerate((nn.bond, nnn.bond), 1):
        c.add_expectation(f"zz{j}",glc.bond_operator(bond, [[0,0,0],[0,0,0],[0,0,4]]))
        c.add_expectation(f"pm{j}",glc.bond_operator(bond, [[1,0,0],[0,1,0],[0,0,0]]))
    s = c.run(threads=1)
    result[str(k)] = {p: [s.expectation(p).at_order(n)[0] for n in s.orders]
                      for p in ["zz1","zz2","pm1","pm2"]}
    if k == 2:  # Spin reversal forces each z mean to zero.
        continue

    # At distance two, subtract the disconnected part on each open interval.
    boundaries = {}
    for length in range(7 if k != 3 else 8, 14):
        m = glc.model(glc.unit_cell([1], coordinates="fractional"))
        sites = [m.add_spin(.5, [i/length]) for i in range(length)]
        for a,b in zip(sites, sites[1:]):
            m.add_exchange(a, b, [0], [[1,0,0],[0,1,0],[0,0,2]])
        c = glc.diagonal_ensemble_nlce(m, initial=glc.product_state([ket]*length),
               order=1, expansion=glc.cells(), arithmetic="double", energy_tolerance=5e-12,
               limits={"max_local_workspace_bytes":8000000000})
        for j,a in enumerate(sites):
            c.add_expectation(str(j), glc.spin("z",site=a))
        s = c.run(threads=1)
        boundaries[str(length)] = [2*s.expectation(str(j),per="cell").at_order(1)[0]
                                   for j in range(length)]
    result[str(k)]["Z"] = boundaries

with open("result.json","w") as f:
    json.dump(result, f, allow_nan=False)
