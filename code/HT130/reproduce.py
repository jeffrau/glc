"""Collins, Tables I and II. Normalized second and fourth Kubo moments."""
import glc
import json

data = {}
for name,cell in [("sc",glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")),
                  ("bcc",glc.unit_cell([1,0,0],[0,1,0],[0,0,1],coordinates="fractional"))]:
    cell.add_site([0,0,0])
    cell.add_site([.5,.5,.5])  # Opposite sublattice
    for s in (.5,1,2.5):
        for sign in (1,-1):  # Uniform FM or staggered AF probe
            m = glc.model(cell,spin=s)
            m.add_exchange(glc.neighbours(cell),-2*sign)
            c = glc.high_temperature(m,order=5,symmetry=True)
            c.add_observable("z",glc.spin("z", weights=[1,sign]))
            r = c.run(threads=1)
            # Double commutator proportional to E. The geometry cancels at β = 0.
            e = glc.Series(r.energy.coefficients[1:])
            chi = glc.Series(r.susceptibility("z").coefficients[1:])
            moment = e/chi
            a = moment/moment.coefficients[0]

            # Current in x at long wavelength, or the staggered torque at Q.
            ops = []
            for b in glc.neighbours(cell):
                i,j,k = b.shift
                dx = 1+j+k if name=="sc" else .5+i
                w = dx if sign==1 else 1
                ops.append([[0,w,0],[-w,0,0],[0,0,0]])
            t = glc.high_temperature(m,order=5,symmetry=True)
            t.add_observable("current",glc.bond_operator(glc.neighbours(cell),tensors=ops))
            v = glc.high_temperature(m,order=3)
            v.add_static_structure_factor({"current":glc.bond_operator(glc.neighbours(cell),tensors=ops)})
            z = t.run(threads=1)
            data[f"{name},{s},{sign}"] = [a.coefficients,a.reciprocal().coefficients,
                v.run(threads=1).variance("current",momentum=[0,0,0]).coefficients,z.susceptibility("current").coefficients,
                chi.coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
