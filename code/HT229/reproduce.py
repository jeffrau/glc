"""Alternating XY chain, Eq. (12). Expand in v_x^o / b with b = 1."""
import glc
import json

model = glc.model()
o = model.add_spin(.5, [0], field=[0, 0, -1.5])
e = model.add_spin(.5, [.5], field=[0, 0, -.5])

def diagonal(x,y,z):
    return [[x,0,0], [0,y,0], [0,0,z]]

links = {}
for key,i,j,r,v in [('12',o,e,0,1),('23',e,o,1,.75),('13',o,o,1,0),('24',e,e,1,0)]:
    links[key] = model.add_exchange(i, j, [r], diagonal(-v, -v/2, 0)).bond

probes = {'odd':glc.spin('z',site=o), 'even':glc.spin('z',site=e)}
for key,link in links.items():
    probes['pair'+key] = glc.bond_operator([link], diagonal(1,-1,0))
    probes['zz'+key] = glc.bond_operator([link], diagonal(0,0,1))

values = {}
for name,op in probes.items():
    calc = glc.local_product(model, blocks=[[o],[e]], order=2)
    calc.add_observable(name, op)
    values[name] = calc.run(threads=1).expectation(name, per='cell').coefficients

with open('result.json','w') as f:
    json.dump(values, f, indent=2, allow_nan=False)
