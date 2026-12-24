"""Three-leg tube and stacked triangular layers in units |J|=1."""
import glc
import json

out = {}
for bulk in [False, True]:
    cell = glc.unit_cell([1,0,0],[0,1,0],[0,0,1]) if bulk else glc.unit_cell([1])
    a,b,c = [cell.add_site([0,0,0] if bulk else [0]) for _ in range(3)]
    for j in [1/6,1/3,.5,1]:
        field = (3 if bulk else 1)*j/2
        model = glc.model(cell, spin=.5, field=[0,0,field])
        for site in (a,b,c):
            model.add_exchange(site,site,[0,0,1] if bulk else [1],-1)
        for left,right in [(a,b),(b,c),(c,a)]:
            offsets = [[0,0,0],[-1,0,0],[-1,-1,0]] if bulk else [[0]]
            for x in offsets:
                if left==c and bulk:
                    x = [x[0]+2,x[1]+1,0]
                model.add_exchange(left,right,x,j)
        calc = glc.ising(model, axes=[[0,0,1],[0,0,1],[0,0,-1]],
                         order=4 if bulk else 6, algorithm="sites")
        calc.add_excitations()
        out[("bulk" if bulk else "tube")+str(j)] = calc.run(threads=2).to_dict()
json.dump(out,open("result.json","w"))
