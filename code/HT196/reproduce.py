"""Blume–Capel free energy, Tables 7 and 8. J sets the unit of energy."""
import json
import glc
import numpy as np

z = glc.spin_components()[2]
zz = np.diag([0, 0, 1])
cubic = np.eye(3).tolist()
data = {}

# Physical Δ and H fixed, then magnetic derivatives at zero external fields.
for D, H in [(0.5, 0.25), (-0.5, 0.5), (0, 0)]:
    m = glc.model(glc.unit_cell(*cubic))
    s = m.add_spin(1, [0, 0, 0])
    m.add_exchange(glc.neighbours(m.cell), (-zz).tolist())
    if D or H:
        m.set_onsite(s, D*z**2 - H*z)
        r = glc.high_temperature(m, order=9, symmetry=True).run(threads=4)
        data[f"physical {D} {H}"] = r.log_partition().coefficients
    else:
        c = glc.high_temperature(m, order=11, field_order=6,
                                 algorithm="abstract_graphs", arithmetic="rational")
        c.add_observable("z", glc.spin("z"))
        r = c.run(threads=6)
        assert r["kernel"] == "integer_marked_graph"
        data["zero"] = r.log_partition().coefficients_text
        for j in (2, 4, 6):
            data[f"field {j}"] = r.field_derivative("z", j).coefficients_text[j:]

# At fixed D,h the bond variance is the second derivative with respect to K.
for A, B in [(0.25, 0.75), (0.375, 0.625)]:
    h = np.arctanh(A/B)
    D = np.log(2*(1-B)/np.sqrt(B*B-A*A))
    for width, count in [(0.17, 18), (0.20, 22)]:
        grid = []
        for K in width*np.polynomial.chebyshev.chebpts1(count):
            m = glc.model(glc.unit_cell(*cubic))
            s = m.add_spin(1, [0, 0, 0])
            m.set_onsite(s, float(D)*z**2 - float(h)*z)
            links = glc.neighbours(m.cell)
            m.add_exchange(links, (-K*zz).tolist())
            c = glc.nlce(m, order=8, betas=1, symmetry=True)
            c.add_observable("b", glc.bond_operator(links, zz.tolist()))
            r = c.run(threads=4)
            grid.append([K, *[row[0] for row in r.susceptibility("b").values]])
        data[f"fixed {A} {B} {width}"] = grid

# A defect d = S - Sz costs d powers of μ. Absorb the polarized neighbours onsite.
bcc = [[-.5,.5,.5],[.5,-.5,.5],[.5,.5,-.5]]
for q, cell in [(4, np.eye(2).tolist()), (6, cubic), (8, bcc)]:
    for S in (1, 1.5):
        n = 7 if q == 6 and S == 1 else 2
        d = np.arange(2*S+1)
        for u, x in [(0.875, 1.5), (0.75, 2.0), (0.8, 0.8)]:
            grids = [(0.4, 14), (0.5, 18)]
            if n == 7:
                grids += [(0.55, 21), (0.60, 22)]
            for width, count in grids:
                grid = []
                for mu in (1+np.polynomial.chebyshev.chebpts1(count))*width/2:
                    v = -d*np.log(mu*u**(q*S)) - d*(2*S-d)*np.log(x)
                    m = glc.model(glc.unit_cell(*cell))
                    m.add_local(np.diag(v).tolist(), {"d": np.diag(d).tolist()},
                                position=[0]*len(cell), physical_spins=1)
                    m.add_product(glc.neighbours(m.cell), "d", "d", float(np.log(u)))
                    c = glc.nlce(m, order=n, betas=1, symmetry=True)
                    c.add_observable("d", glc.onsite([np.diag(d).tolist()]))
                    r = c.run(threads=2)
                    grid.append([mu, *[row[0] for row in r.susceptibility("d").values]])
                data[f"low {q} {S} {u} {x} {width}"] = grid

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
