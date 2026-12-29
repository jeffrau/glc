"""Fig. 9. Powder average of the neutron intensity minus its value at 5 K.

Use A13 with the tensor of each site at its own endpoint and the polynomials
of Ref. 33, F14–16. Also retain the repeated endpoint as printed in A13 and
the alternative uv, vw, w² terms. Only the form factor changes in the κ/4 trial.
The vertical axis has arbitrary units. Compare signs and the existence of a
single positive scale, and show ratios to the first visible 0.2 K point.
"""
import csv
import json
import math

import numpy as np

# Angstroms. Sn and Zr use the nominal cells in the related model calculations.
# Hf uses the powder refinement of Porée et al., Phys. Rev. Mater. 6, 044406.
spacing = dict(a=10.6516, b=10.6516, c=10.6938, d=10.6938, e=10.6938, f=10.7)
signs = np.array([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]])
X = signs*[-2,1,1]/np.sqrt(6)
Y = signs*[0,-1,1]/np.sqrt(2)
Z = signs/np.sqrt(3)

def moments(i, n, theta, alternate):
    # Three radial coefficients multiply the dipole, quadratic and linear terms.
    x,y,z = X[i],Y[i],Z[i]
    u,v,w = np.split(n @ np.stack([x,y,z]).T, 3, axis=1)
    a = np.zeros((len(n),3,3,3))  # direction, radial power, spin axis, lab axis
    a[:,0,2] = z
    a[:,1,0] = 24*np.sqrt(5)*((u*u-v*v)*x - 2*(u*v if alternate else v*v)*y)
    a[:,1,1] = 24*np.sqrt(5)*(-2*u*v*x + (v*v-u*u)*y)
    a[:,1,2] = -168/np.sqrt(5)*w*(u*x + (v if alternate else u)*y) + z
    if alternate:
        a[:,1,2] -= 3*w*w*z
    else:
        a[:,2,2] = -3*w*z

    s,c = np.sin(theta), np.cos(theta)
    a[:,:,0], a[:,:,2] = c*a[:,:,0]+s*a[:,:,2], c*a[:,:,2]-s*a[:,:,0]
    return a

def shells(state, alternate=False, repeat=False, order=8):
    # The transverse projector times the two matrix elements is a polynomial
    # of degree at most six in the direction n. Integrate its harmonics with
    # Gauss–Legendre in cos θ and uniform azimuth. Opposite displacements pair
    # into a cosine, so only l = 0, 2, 4, 6 enter the plane-wave integral.
    z, weight = np.polynomial.legendre.leggauss(order)
    phi = np.arange(2*order)*np.pi/order
    w = np.repeat(weight/(4*order),len(phi))
    r = np.sqrt(1-z*z)[:,None]
    n = np.stack([r*np.cos(phi), r*np.sin(phi), z[:,None]+0*phi], axis=2).reshape(-1,3)
    m = [moments(i,n,state["theta_pi"]*np.pi,alternate) for i in range(4)]
    d2 = sorted({sum(x*x for x in d) for _,_,d,_ in state["pairs"]})
    out = np.zeros((4,len(d2),3,3,4))
    for i,left in enumerate(m):
        perp = left - np.sum(left*n[:,None,None,:],axis=-1,keepdims=True)*n[:,None,None,:]
        for j in range(4):
            right = m[i] if repeat else m[j]
            M = np.einsum("naxk,nbxk->nabx",perp,right).reshape(len(n),-1)
            d,C = zip(*[(d,v) for a,b,d,v in state["pairs"] if (a,b)==(i,j)])
            C = np.array(C)
            difference = C[:,:,:4] - C[:,:,4:5]
            norm2 = np.sum(np.square(d),axis=1)
            shells = np.searchsorted(d2,norm2)
            angle = (d @ n.T)/np.sqrt(np.maximum(norm2[:,None],1))
            for l in (0,2,4,6):
                P = np.polynomial.legendre.legval(angle, [0]*l+[1])
                U = ((P*w) @ M).reshape(-1,3,3,3)
                coefficient = np.einsum("dabx,dxt->dabt",U,difference)
                np.add.at(out[l//2],shells,(-1)**(l//2)*(2*l+1)*coefficient)
    return np.sqrt(d2)/4, out

def bessel(x):
    # Spherical j_l, with a power series near zero to avoid cancellation
    # in the upward recurrence. No general-purpose special functions needed.
    u = np.maximum(2.,x)
    j = [np.sin(u)/u, np.sin(u)/u**2-np.cos(u)/u]
    for l in range(1,6):
        j.append((2*l+1)*j[-1]/u-j[-2])
    small = x<2
    t = x[small]
    for l in (0,2,4,6):
        term = t**l/math.prod(range(1,2*l+2,2))
        series = term.copy()
        for k in range(1,16):
            term *= -t*t/(2*k*(2*l+2*k+1))
            series += term
        j[l][small] = series
    return j[::2]

def intensity(expansion, Q, a, reduction):
    distances, weights = expansion
    waves = bessel(np.outer(Q, a*distances))
    response = sum(j @ w.reshape(len(distances),-1) for j,w in zip(waves,weights))
    k = reduction*2*Q*.529177210903/17
    t = k*k
    f1 = (35+364*t-3760*t**2+2880*t**3)/(35*(1+4*t)**8)
    f3 = (9+200*t-240*t**2)/(9*(1+4*t)**8)
    F = np.array([9*f1/7, 3*f3*t/(7*np.sqrt(5)), 3*f3*k/(7*np.sqrt(5))])
    return np.einsum("qabt,aq,bq->qt",response.reshape(-1,3,3,4),F,F)

def compare(panel, state, rows):
    q = np.array([float(r["Q"]) for r in rows])
    T = np.array([float(r["temperature"]) for r in rows])
    Q, index = np.unique(q, return_inverse=True)
    column = [state["T"].index(t) for t in T]
    anchor = np.argmin(np.where(T==.2,q,np.inf))
    y = np.array([float(r["intensity"]) for r in rows])
    w = np.array([float(r["half_width"]) for r in rows])
    # The two appearances of the anchor are the same point. Elsewhere propagate
    # both source intervals. The symmetric display uses the enclosing half-width.
    source = y/y[anchor]
    bounds = np.array([(y+s*w)/(y[anchor]+u*w[anchor]) for s in [-1,1] for u in [-1,1]])
    bounds[:,anchor] = 1
    for i,r in enumerate(rows):
        lo,hi = min(bounds[:,i]),max(bounds[:,i])
        r.update(power=state["order"], anchor=int(i==anchor), source=source[i],
                 lower=lo, upper=hi, allowance=max(hi-source[i],source[i]-lo))

    for alternate, repeat, suffix in [(False,False,""), (False,True,"_ii"),
                                      (True,False,"_alt"), (True,True,"_alt_ii")]:
        waves = shells(state, alternate, repeat)
        for label, scale in [("physical",1.),("quarter",.25)]:
            key = label+suffix
            prediction = intensity(waves,Q,spacing[panel],scale)[index,column]
            # The raw prediction and both bounds on a common multiplier retain
            # information lost on dividing by the anchor.
            eps = 2e-9+2e-10*abs(y)
            spread = w+eps
            lo,hi = np.sort([(y-spread)/prediction,(y+spread)/prediction],axis=0)
            print(panel,key,"scale interval",max(0,max(lo)),min(hi))
            for i,r in enumerate(rows):
                r[key+"_raw"] = prediction[i]
                r[key+"_min_scale"] = lo[i]
                r[key+"_max_scale"] = hi[i]
                r[key+"_sign"] = ("unresolved" if abs(y[i])<=spread[i] or abs(prediction[i])<=eps[i]
                                  else "same" if prediction[i]*y[i]>0 else "opposite")
                if not suffix:
                    r[key] = prediction[i]/prediction[anchor]
                    r[key+"_minus_paper"] = r[key]-source[i]

with open("result.json") as f:
    states = json.load(f)
with open("reference.csv") as f:
    points = list(csv.DictReader(f))
for panel,state in states.items():
    compare(panel,state,[r for r in points if r["panel"]==panel])
with open("comparison.csv","w",newline="") as f:
    writer = csv.DictWriter(f,fieldnames=list(points[0]))
    writer.writeheader()
    writer.writerows(points)
