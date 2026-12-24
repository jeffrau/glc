"""Linear chain, Appendix B. Compare the static and equal-time spin responses."""
import glc
import json

sx, sy, sz = glc.spin_components()
data = {}
for s in (.5,1):
    for g,h,t,d in [(1,0,0,0),(.5,0,0,1),(1,.5,.5,0),(.5,-1,.25,-.5),(0,.5,1,.5)]:
        m = glc.model()
        sites = [m.add_spin(s, [j/4], onsite=-d * sz**2) for j in range(4)]
        for i,a in enumerate(sites):
            for j,x,z in [(i+1,g,1),(i+2,t,h)]:  # both exchange directions in Eq. (2.1)
                m.add_exchange(a,sites[j%4],[j//4],[[-2*x,0,0],[0,-2*x,0],[0,0,-2*z]])
        # Squared mean weight one, with support at ±K for K = 0, π/2 and π.
        for i,w in enumerate(([1,1,1,1],[1,1,-1,-1],[1,-1,1,-1])):
            for k in ("x", "z"):
                c = glc.high_temperature(m,order=5)  # χ to β⁴ gives the first correction to M₂
                c.add_observable(k,glc.spin(k, weights=w))
                c.add_covariances()
                r = c.run(threads=1)
                data[f"{s},{g},{h},{t},{d},{i},{k}"] = [
                    r.susceptibility(k).coefficients,r.variance(k).coefficients]

with open("result.json","w") as f:
    json.dump(data,f,allow_nan=False)
