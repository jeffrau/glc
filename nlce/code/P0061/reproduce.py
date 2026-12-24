import glc, json
from math import sqrt
from itertools import combinations

with open("models.json") as f:
    jobs = json.load(f)
cell = glc.unit_cell([0,1,1],[1,0,1],[1,1,0],coordinates="fractional")
sites = [cell.add_site(p) for p in ([0,0,0],[.5,0,0],[0,.5,0],[0,0,.5])]
d = [[0,0,0],[-1,0,0],[0,-1,0],[0,0,-1]]
units = glc.units([sites,[s.at(t) for s,t in zip(sites,d)]])
m = glc.model(cell,spin=.5)
zz,pm,pp,zp = .128,.138,.044,-.188
for shifts in [[(0,0,0)]*4,d]:
    for i,j in combinations(range(4),2):
        # The local bond phase is determined by the pair of sublattices.
        x,y = [(1,0),(-.5,sqrt(3)/2),(-.5,-sqrt(3)/2)][(i^j)-1]
        J = [[2*(-pm+pp*x),-2*pp*y,-2*zp*x],[-2*pp*y,2*(-pm-pp*x),-2*zp*y],[-2*zp*x,-2*zp*y,zz]]
        delta = [v-u for u,v in zip(shifts[i],shifts[j])]
        m.add_exchange(sites[i],sites[j],delta,[[a*11.604518121550083 for a in row] for row in J])
data = {}
for key,p in jobs.items():
    c = glc.nlce(m,expansion=units,solver="ed",arithmetic="double",dense_solver="auto",
                 limits=dict(nlce_plan_sectors=True),**p)
    if key=="kubo_3":
        c.add_observable("Mx",glc.spin([-2*4.2/sqrt(6),0,1.93/sqrt(3)],weights=[1,1,-1,-1]))
    r = c.run(threads=1)
    grid = r.susceptibility("Mx") if key=="kubo_3" else r.heat_capacity()
    data[key] = {p["order"]:grid.at_order(p["order"])}
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
