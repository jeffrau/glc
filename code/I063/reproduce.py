"""Ordered expansion of the uniform spin-one antiferromagnetic chain."""
import glc
import json

m = glc.model()
m.add_spin(1)
# Rotate the odd sites by π about y. A uniform z probe now measures Néel order.
m.add_exchange(glc.neighbours(m.cell),[[-1,0,0],[0,1,0],[0,0,-1]])
c = glc.ising(m,axes=[[0,0,1]],order=18,algorithm="sites",symmetry=True)
z = glc.spin("z")
c.add_observable("M",z)
c.add_static_structure_factor({"z":z})
r = c.run(threads=1)
data = {"A":[r.expectation("M").coefficients,r.variance("z",momentum=[0]).coefficients]}

# M is isotropic. C is the XY endpoint Δ⁻¹ = 0 of the corrected phase diagram.
for point,jz in [("M",1),("C",0)]:
    dimer = glc.model()
    a,b = dimer.add_spin(1,[0]),dimer.add_spin(1,[.5])
    dimer.add_exchange(glc.neighbours(dimer.cell),[[1,0,0],[0,1,0],[0,0,jz]])
    probe = z if jz else glc.spin("x")
    calc = glc.local_product(dimer,blocks=[[a,b]],order=5)
    calc.add_static_structure_factor({"AF":probe},momenta=[[1]])
    r = calc.run(threads=1)
    data[point] = [r.variance("AF",momentum=[1]).coefficients,
                   r.correlation_length_squared("AF",momentum=[1]).coefficients]
    if jz:
        f = glc.local_product(dimer,blocks=[[a,b]],order=5)
        f.add_static_response(glc.spin("z", weights=[1,-1]))
        data[point].append(f.run(threads=1).static_response().susceptibility.coefficients)


import numpy as np
# One nine-state block per strong bond. Each weak link joins right and next left.
plus = np.diag([1.,1.],1)*np.sqrt(2)
spins = [(plus+plus.T)/2, (plus-plus.T)/(2j), np.diag([1.,0.,-1.])]
dot = sum(np.kron(s,s) for s in spins)
ops = {"strong":dot}
for i,x in enumerate(spins):
    for side in ("L","R"):
        def embed(y):
            return np.kron(y,np.eye(3)) if side=="L" else np.kron(np.eye(3),y)
        ops[side+str(i)] = embed(x)
        for j,y in enumerate(spins):
            ops[side+str(i)+str(j)] = embed(x@y)
ops["af"] = ops["L2"]-ops["R2"]

for beta in (0,1,50):
    model = glc.model()
    block = model.add_local(dot-beta*(dot@dot),ops)
    bond = model.cell.bond(block,block,[1])
    for i in "012":
        model.add_product(bond,"R"+i,"L"+i)
        for j in "012":
            model.add_product(bond,"R"+i+j,"L"+i+j,-beta)

    c = glc.local_product(model,order=5)
    c.add_static_structure_factor({k:glc.operator(block,k) for k in ["L2","R2"]})
    r = c.run(threads=1)
    sums = np.zeros((2,6))
    for i,a in enumerate(["L2","R2"]):
        for j,b in enumerate(["L2","R2"]):
            for (dx,_,_),series in r.connected_correlations(a,b).items():
                d = 2*dx+j-i
                sums += 1.5*(-1)**d*np.array([[1],[d*d]])*np.real(series)
    data["corr"+str(beta)] = sums.tolist()


    c = glc.local_product(model,order=5)
    c.add_static_response(glc.operator(block,"af"))
    data["chi"+str(beta)] = c.run(threads=1).static_response(per="cell").susceptibility.coefficients


with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
