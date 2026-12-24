import glc, json

# For each connected graph the first k spins lie on the left of the cut.
with open("cuts.json") as f:
    graphs = json.load(f)
data = {}
for j in range(10,251,3):
    J = j/100
    data[j] = []
    for n,k,edges,_,_ in graphs:
        degree = [0]*n
        for a,b in edges:
            degree[a] += 1
            degree[b] += 1
        m = glc.model(glc.unit_cell([1], coordinates="fractional"))
        sites = []
        for i in range(n):
            x = i/(2*k) if i<k else .5+(i-k)/(2*(n-k))
            sites.append(m.add_spin(.5,[x],field=[1,0,J*(4-degree[i])/2]))
        for a,b in edges:
            m.add_exchange(sites[a],sites[b],[0],[[0,0,0],[0,0,0],[0,0,-J]])
        c = glc.nlce(m,order=1,expansion=glc.cells(),ground_state=True)
        r = glc.renyi_entropy(c,planes=[([1],.5)],indices=[.5],threads=1)
        data[j].append(r.entropy(.5).at_order(1)[0])
with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
