"""Ising expansion of the chain and dimer expansions in Tables III–VIII."""
import glc
import json
from math import sqrt

chain = glc.model()
chain.add_spin(.5)
# Rotate alternate spins by π about y so staggered magnetization becomes uniform.
chain.add_exchange(glc.neighbours(chain.cell),[[-1,0,0],[0,1,0],[0,0,-1]])
calc = glc.ising(chain,axes=[[0,0,1]],order=22,algorithm="sites",symmetry=True)
calc.add_observable("P",glc.spin([0,0,2]))
r = calc.run(threads=1)
data = {"ising":[r.energy.coefficients,r.expectation("P").coefficients]}

# The origin and the spin one spacing along x form the reference dimer.
cells = {"chain":([[2]],[0],7), "columnar":([[2,0],[0,1]],[0,.5],6),
         "staggered":([[2,0],[1,1]],[0,0],5),
         "honeycomb":([[1.5,sqrt(3)/2],[1.5,-sqrt(3)/2]],[0,0],6)}
for name,(axes,q,n) in cells.items():
    cell = glc.unit_cell(*axes,coordinates="cartesian")
    a = cell.add_site([0]*len(q))
    b = cell.add_site([1]+[0]*(len(q)-1))
    m = glc.model(cell,spin=.5)
    m.add_exchange(glc.neighbours(cell),1)
    z = glc.spin("z", weights=[1,-1])
    c = glc.local_product(m,blocks=[[a,b]],order=n,symmetry=True)
    c.add_static_structure_factor({"z":z},momenta=[q])
    r = c.run(threads=1)
    f = glc.local_product(m,blocks=[[a,b]],order=n,symmetry=True)
    f.add_static_response(z,wavevector=q)
    energy = r.energy
    if name=="chain":  # Table IV extends the energy series to order 15.
        e = glc.local_product(m,blocks=[[a,b]],order=15,symmetry=True)
        energy = e.run(threads=1).energy
    data[name] = [energy.coefficients,r.variance("z",momentum=q).coefficients,
                  r.correlation_length_squared("z",momentum=q).coefficients,
                  f.run(threads=1).static_response().susceptibility.coefficients]


# Table VI. Transverse exchange is the expansion variable.
for ratio in [1,.8,.4]:
    m = glc.model(glc.unit_cell([2]))
    a,b = m.add_spin(1,[0]),m.add_spin(1,[1])
    m.add_exchange(a,b,[0],1)
    m.add_exchange(b,a,[1],ratio)
    z = glc.spin("z",weights=[1,-1])
    c = glc.ising(m, axes=[[0,0,1],[0,0,-1]], order=18 if ratio==1 else 16,
                  algorithm="sites", symmetry=True)
    c.add_observable("M",z)
    c.add_static_structure_factor({"z":z},momenta=[[0]])
    r = c.run(threads=2)
    key = "i"+str(ratio)
    data[key] = [r.energy.coefficients,r.expectation("M").coefficients,
                 r.variance("z",momentum=[0]).coefficients]
    if ratio==1:
        data[key].append(r.correlation_length_squared("z",momentum=[0]).coefficients[:15])

# Table VII. Delta weights the two transverse spin components.
for delta in [0.6,1,1.6]:
    m = glc.model(glc.unit_cell([2]))
    a,b = m.add_spin(1,[0]),m.add_spin(1,[1])
    m.add_exchange(glc.neighbours(m.cell),[[delta,0,0],[0,delta,0],[0,0,1]])
    n = 5 if delta==1 else 4
    z = glc.spin("z",weights=[1,-1])
    x = glc.spin("x",weights=[1,-1])
    c = glc.local_product(m,blocks=[[a,b]],order=n)
    c.add_static_structure_factor({"x":x,"z":z},momenta=[[0]])
    r = c.run(threads=2)
    f = glc.local_product(m,blocks=[[a,b]],order=n)
    f.add_static_response(z)
    chi = f.run(threads=2).static_response().susceptibility
    energy = r.energy
    if delta==1:
        energy = glc.local_product(m,blocks=[[a,b]],order=11).run(threads=2).energy
    data["a"+str(delta)] = [energy.coefficients,chi.coefficients]
    for key in ("x","z"):
        data["a"+str(delta)] += [r.variance(key,momentum=[0]).coefficients,
                            r.correlation_length_squared(key,momentum=[0]).coefficients]
    data["a"+str(delta)].append([v.real for v in r.physical_correlation("z",a,a)])

# Table VIII. A spin-one dimer is a nine-state site.
import numpy as np
p = np.diag([1.,1.],1)/np.sqrt(2.)
S = [p+p.T, -1j*(p-p.T), np.diag([1.,0.,-1.])]
A,B = [[np.kron(x,np.eye(3)) for x in S], [np.kron(np.eye(3),x) for x in S]]
dot = sum(x@y for x,y in zip(A,B))
ops = {"bond":dot}
for side,spin in zip("ab",[A,B]):
    for i,x in enumerate(spin):
        ops[side+str(i)]=x
        for j,y in enumerate(spin):
            ops[side+str(i)+str(j)] = (x@y+y@x)/2
# A singlet subchain has no tensor expectation of positive rank.
# Each occupied weak link in the energy therefore occurs at least twice.
# Five weak links suffice through order 11. A weak measurement is one insertion.
for beta in [1,50]:
    segments = []
    for size in (5,6):
        m = glc.model(glc.unit_cell([2*size]))
        blocks = [m.add_local(dot-beta*dot@dot,ops,physical_spins=2) for _ in range(size)]
        terms = [glc.operator(a,"bond",-1) for a in blocks]
        for a,b in zip(blocks,blocks[1:]):
            link = m.cell.bond(a,b,[0])
            for i in range(3):
                m.add_product(a,"b"+str(i),b,"a"+str(i),[0],1+beta/2)
                terms.append(glc.product(link,"b"+str(i),"a"+str(i)))
                for j in range(3):
                    m.add_product(a,f"b{i}{j}",b,f"a{i}{j}",[0],-beta)
        calc = glc.local_product(m,order=11)
        calc.add_observable("D",glc.components(terms))
        res = calc.run(threads=2)
        segments.append((np.array(res.energy_per_cell.coefficients),
                         np.array(res.expectation("D",per="cell").coefficients[:11])))
    energy,D = [(y-x).tolist() for x,y in zip(*segments)]
    m = glc.model(glc.unit_cell([2]))
    a = m.add_local(dot-beta*dot@dot,ops,physical_spins=2,offsets={"a2":[0],"b2":[1]})
    # (S.S)^2 is the symmetrized tensor contraction minus S.S/2.
    for i in range(3):
        m.add_product(a,"b"+str(i),a,"a"+str(i),[1],1+beta/2)
        for j in range(3):
            m.add_product(a,f"b{i}{j}",a,f"a{i}{j}",[1],-beta)
    z = glc.components([glc.operator(a,"a2"),glc.operator(a,"b2",-1)])
    c = glc.local_product(m,order=5)
    c.add_static_structure_factor({"z":z},momenta=[[0]])
    r = c.run(threads=2)
    f = glc.local_product(m,order=5)
    f.add_static_response(z)
    data["b"+str(beta)] = [energy,D,r.variance("z",momentum=[0]).coefficients,
                       r.correlation_length_squared("z",momentum=[0]).coefficients,
                       f.run(threads=2).static_response().susceptibility.coefficients]

with open("result.json", "w") as f:
    json.dump(data, f, allow_nan=False)
