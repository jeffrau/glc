import math, csv, json
from fractions import Fraction

import math, csv, json
import csv
import json
from hashlib import sha256

# Verify the physical keys, multiplicities and allowances in any row order.
# Published values remain editable so discrepancies can be tested.
value_fields = set(['source'])
inventory = {
    "reference.csv": "fc770c570ba0c6742f4637f0a7275c68ec97ffe7b5bf2b53e01c909501b10243",
    "support.csv": "abd4984706936ba4ba479f2cc2c3b48ad4474765725fe9739f84791823d5cd1a",
    "transport.csv": "cabc63b4937d68aa0f2011844a5cd1635edafea0b6c8c5bdf20f3ae874100022"
}
for filename, digest in inventory.items():
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if not rows or len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError(f"Missing rows or duplicate columns in {filename}")
    if any(None in r or None in r.values() or any(not r[k].strip() for k in r.keys() & value_fields)
           for r in rows):
        raise ValueError(f"Incomplete reference in {filename}")
    keys = sorted(sorted((k, v) for k, v in row.items() if k not in value_fields) for row in rows)
    if sha256(json.dumps(keys).encode()).hexdigest() != digest:
        raise ValueError(f"Changed reference keys or allowances in {filename}")


import csv, json, numpy as np
from math import sqrt, pi, exp

with open("result.json") as f:
    spin, currents = json.load(f)
with open("kagome.json") as f:
    g = json.load(f)
with open("support.csv") as f:
    pairs = list(csv.DictReader(f))
index = {tuple(int(r[k]) for k in ("i","j","dx","dy")): j for j,r in enumerate(pairs)}
r = np.array([[int(p["x"])/2, sqrt(3)*int(p["y"])/2] for p in pairs])
distance = np.linalg.norm(r,axis=1)
shell = np.array([p["shell"] for p in pairs])
moments = np.zeros((2,8,len(pairs),len(g["T"])))
for n,order in enumerate(spin):
    for p in order:
        if p["quantity"] == "covariance":
            a,b = p["delta"][:2]
            moments[0,n,index[p["a"],p["b"],a,b]] = np.array(p["values"])[:,0]

# Divergence at the endpoints of each oriented current, before subcluster subtraction.
local = {}
for name,rows in currents.items():
    graph = g["graphs"][name]
    D = np.zeros((len(graph["basis"]),len(graph["links"])))
    Q = np.zeros((len(g["T"]),D.shape[1],D.shape[1]))
    for l,(i,j,_) in enumerate(graph["links"]):
        D[i,l],D[j,l] = -1,1
    for p in rows:
        if p["quantity"] == "covariance":
            Q[:,p["a"],p["b"]] = np.array(p["values"])[:,0]
    local[name] = D @ Q @ D.T
with open("transport.csv") as f:
    for p in csv.DictReader(f):
        n,i,j,a,b,u,v,c = [int(p[k]) for k in ("order","i","j","dx","dy","u","v","coefficient")]
        moments[1,n,index[i,j,a,b]] += c*local[p["job"]][:,u,v]
moments = moments.cumsum(axis=1)/3

def gaussian(u,v,w,t):
    variance = v/u
    return 2*u*np.exp(-w*w/(2*variance))/np.sqrt(2*pi*variance)/(1+np.exp(w/t))

with open("reference.csv") as f:
    refs = list(csv.DictReader(f))
results = []
cuts = dict(zip("abcd",[.1,.3,.7,1.]))
for row in refs:
    o,op = row["observable"],row["transform"]
    x,t = float(row["x"]),float(row["T"])
    m = moments[:,int(row["power"]),:,g["T"].index(t)]
    alternative = ""
    if o.startswith("f2"):
        group = "d0" if op=="onsite" else op.split("_",2)[2]
        value = m[int(o[2]=="b"),shell==group].sum()
        alternative = abs(value)
    elif o.startswith("f4"):
        value = m[0] @ np.cos(r @ [x,float(op[3:])])
    elif o=="f8":
        value = m[0] @ np.sinc(x*3.4*distance/pi)
        alternative = 4*pi*value
    else:
        k = op.split("_")[2] if op.startswith("eq9") else op.split("_")[0]
        wave = [4*pi/3,0] if k=="K" else [pi,-pi/sqrt(3)]
        u,v = m[:,shell=="d0"].sum(axis=1) if k=="onsite" else m @ np.cos(r @ wave)
        if o.startswith("f5"):
            value = {0:u,2:v,4:3*v*v/u,6:15*v**3/u**2}[int(o[-1])]
        else:
            w = float(op.split("=")[1])
            value = gaussian(u,v,w,t)
            alternative = gaussian(u,v,-(cuts[o[2]] if o.startswith("f7") else w),t)
    delta = value-float(row["source"])
    status = "ungraded" if not row["tolerance"] else "match" if abs(delta)<=float(row["tolerance"]) else "mismatch"
    results.append(dict(row,actual=value,residual=delta,alternative=alternative,status=status))
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=results[0])
    writer.writeheader()
    writer.writerows(results)

# All visible map pixels. The powder calculation averages both moments first.
with open("maps.json") as f:
    pixels = json.load(f)
with open("maps.csv","w",newline="") as f:
    out = csv.writer(f)
    out.writerow(["panel","T","x","y","source","width","actual","residual","alternative"])
    for panel in sorted({p["panel"] for p in pixels}):
        points = [p for p in pixels if p["panel"]==panel]
        t = float(points[0]["T"])
        m = moments[:,7,:,g["T"].index(t)]
        x,y = np.array([(p["x"],p["y"]) for p in points]).T
        if panel.startswith("f4"):
            values = np.cos(np.outer(x,r[:,0])+np.outer(y,r[:,1])) @ m[0]
            alt = [""]*len(values)
        else:
            u,v = m @ np.sinc(3.4*np.outer(distance,x)/pi)
            values = gaussian(u,v,y,t)
            u,v = m @ np.sinc(3.42*np.outer(distance,x)/pi)
            alt = 4*pi*gaussian(u,v,-y,t)
        for p,val,a in zip(points,values,alt):
            out.writerow([panel,t,p["x"],p["y"],p["source"],p["width"],val,val-p["source"],a])
