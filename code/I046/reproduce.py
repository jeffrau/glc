import glc, json
D = 2
cell = glc.unit_cell([1,0],[0,1]) if D==2 else glc.unit_cell([1])
a,b = [cell.add_site([0]*D) for _ in range(2)]
m = glc.model(cell,spin=1)
m.add_exchange(a,b,[0]*D,1)
for u in (a,b):
    for i in range(D):
        m.add_exchange(u,u,[int(i==j) for j in range(D)],1)
calc=glc.local_product(m,blocks=[[a,b]],order=5)
calc.add_excitations()
calc.add_static_response(glc.spin("z",weights=[1,-1]),wavevector=[.5]*D)
r=calc.run(threads=2)
q=r.band_branches([[.5]*D])[0]["branches"][0]["energy"]
json.dump({"chi":r.static_response().susceptibility.coefficients,"gap":q},open("result.json","w"))
