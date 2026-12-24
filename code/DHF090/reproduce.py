"""Table I. Dlog-Padé poles of the alternating chain's gap and susceptibility."""
import json

import glc

cell = glc.unit_cell([1])
a, b = cell.add_site([0]), cell.add_site([0])

def chain(y):
    model = glc.model(cell, spin=0.5)
    model.add_exchange(a, b, [0], 1)  # The strong dimer sets the energy unit.
    model.add_exchange(b, a, [1], 1)  # Weak bond λ.
    if y:
        for site in (a, b):
            model.add_exchange(site, site, [1], y)  # Second neighbour yλ.
    return model

data = {}
for key, y in [('0',0),('2411',.2411)]:
    model = chain(y)
    for kind in ('gap','chi'):
        n = 11
        calc=glc.local_product(model,blocks=[[a,b]],order=n,
            wave_storage='sparse' if kind=='gap' else 'auto',
            limits=dict(max_local_workspace_bytes=16*1024**3,worker_batch_size=16))
        if kind=='gap':
            calc.add_excitations()
            band, = calc.run(threads=3).branches([0])
            seq = band.energy
        else:
            calc.add_static_response(glc.spin('z',weights=[1,-1]),wavevector=[0])
            seq = calc.run(threads=2).static_response().susceptibility
        data[kind+'_'+key]=seq.coefficients
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
