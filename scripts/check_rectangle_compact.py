#!/usr/bin/env python3
"""Check ordered-TFIM rectangle compact support against full states and exact 1D series."""
import argparse,copy,hashlib,json,math,subprocess,tempfile,time
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def base(dim=2,order=9,field=(.6,.8,0),couplings=(1.,.7),probe=(0,0,1)):
    bonds=[]
    for axis in range(dim):
        delta=[0,0,0];delta[axis]=1
        bonds.append({"a":0,"b":0,"delta":delta,"J":[[0,0,0],[0,0,0],[0,0,-couplings[axis]]]})
    cfg={"model":{"name":"Ordered TFIM rectangle support audit","dimension":dim,"field":list(field),"sites":[{"twice_spin":1}],"bonds":bonds},
         "expansion":{"kind":"ising","algorithm":"rectangles","order":order,"excitations":False,"reference_axes":[[0,0,1]]},
         "symmetry":{"enabled":False},"limits":{"max_states":65536,"threads":1}}
    if probe is not None:cfg["observable"]={"kind":"spin","direction":list(probe)}
    return cfg

def cases():
    yield "chain_energy_even_10",base(1,10,(1,0,0),(1,1),None),False
    yield "chain_longitudinal_odd_9",base(1,9,(1,0,0),(1,1)),False
    yield "chain_transverse_odd_9",base(1,9,(1,0,0),(1,1),(1,0,0)),True
    yield "chain_complex_transverse_y_9",base(1,9,(.6,.8,0),(1,1),(0,1,0)),True
    yield "chain_complex_orthogonal_probe_7",base(1,7,(.6,.8,0),(1,1),(.8,-.6,0)),True
    yield "chain_mixed_probe_first_order",base(1,1,(.6,.8,0),(1,1),(.3,-.2,.7)),True
    c=base(1,7);c["observable"]={"kind":"onsite","matrices":[[[.9,0],[0,.3]]]}
    yield "chain_diagonal_offset_7",c,False
    yield "square_longitudinal_even_12",base(2,12,(1,0,0),(1,1)),False
    yield "square_transverse_odd_11",base(2,11,(1,0,0),(1,1),(1,0,0)),True
    yield "anisotropic_square_complex_longitudinal_10",base(2,10),False
    yield "anisotropic_square_complex_y_9",base(2,9,probe=(0,1,0)),True
    yield "anisotropic_square_complex_mixed_7",base(2,7,probe=(.3,-.2,.7)),True
    yield "square_transverse_first_order",base(2,1,(.6,.8,0),(1,1),(0,1,0)),True
    yield "square_longitudinal_first_order",base(2,1),False
    yield "square_stable_longitudinal_field_9",base(2,9,(.6,.8,.2),(1,.7),(.2,.4,.8)),True
    c=base(2,8);c["observable"]={"kind":"onsite","matrices":[[[.7,0],[0,.7]]]}
    yield "square_identity_offset_8",c,False

def reject_cases():
    # For the first unstable 2x3 box, the all-six-flipped state is outside
    # radius four; every <=4-flip state remains positive.
    yield "hidden_six_flip_instability",base(2,8,(.6,.8,-.9),(1,1))
    yield "hidden_six_flip_degeneracy",base(2,8,(.6,.8,-2.5),(3,3))

def binomial(a,n):
    v=Fraction(1)
    for j in range(n):v*= (a-j)/(j+1)
    return v

def exact_chain(cfg,N):
    J=-cfg["model"]["bonds"][0]["J"][2][2]
    hx,hy,hz=cfg["model"]["field"];assert hz==0
    r2=hx*hx+hy*hy
    e=[0.]*(N+2);e[0]=-J/4
    for k in range(1,(N+1)//2+1):
        e[2*k]=-J/4*float(binomial(Fraction(1,2),k)**2)*(4*r2/J**2)**k
    q=None
    if "observable" in cfg:
        ob=cfg["observable"];offset=0
        if ob["kind"]=="spin":ax,ay,az=ob["direction"]
        else:
            a=ob["matrices"][0][0][0];b=ob["matrices"][0][1][1]
            offset=(a+b)/2;ax=ay=0;az=a-b
        q=[-(ax*hx+ay*hy)/r2*(n+1)*e[n+1] for n in range(N+1)]
        q[0]+=offset
        for k in range(N//2+1):q[2*k]+=.5*az*float(binomial(Fraction(1,8),k))*(-4*r2/J**2)**k
    return e[:N+1],q

def run(binary,selected=None):
    records=[];checks=0;maximum=0.
    def check(a,b,label):
        nonlocal checks,maximum
        error=abs(a-b);checks+=1;maximum=max(maximum,error)
        assert math.isfinite(error) and error<=2e-10*(1+abs(a)),(label,a,b,error)
    with tempfile.TemporaryDirectory(prefix="glc-rectangle-compact-") as td:
        path=Path(td)/"input.json"
        for name,cfg,qoff in cases():
            if selected and name not in selected:continue
            data=[];times=[];start_checks=checks
            for flag in [False,True]:
                c=copy.deepcopy(cfg);c["limits"]["compact_states"]=flag;path.write_text(json.dumps(c))
                start=time.monotonic();r=subprocess.run([str(binary),"run",str(path)],text=True,capture_output=True)
                assert r.returncode==0,(name,flag,r.stderr)
                data.append(json.loads(r.stdout));times.append(time.monotonic()-start)
            full,small=data;N=cfg["expansion"]["order"]
            assert full["computed_order"]==small["computed_order"]==N
            assert full["series"].keys()==small["series"].keys()
            for key,left in full["series"].items():
                right=small["series"][key];assert left["known_order"]==right["known_order"]
                assert len(left["coefficients"])==len(right["coefficients"])
                for n,(a,b) in enumerate(zip(left["coefficients"],right["coefficients"])):check(a,b,(name,key,n,"compact"))
            if cfg["model"]["dimension"]==1:
                e,q=exact_chain(cfg,N)
                for n,(a,b) in enumerate(zip(e,small["series"]["energy_per_site"]["coefficients"])):check(a,b,(name,"exact_chain_energy",n))
                if q is not None:
                    for n,(a,b) in enumerate(zip(q,small["series"]["observable_per_site"]["coefficients"])):check(a,b,(name,"exact_chain_Q",n))
            fd=full["largest_cluster_states"];sd=small["largest_cluster_states"];assert sd<=fd
            if qoff and N==1:assert sd==2,(name,sd)
            if "identity" in name:
                for n,b in enumerate(small["series"]["observable_per_site"]["coefficients"]):check(.7 if n==0 else 0.,b,(name,"identity",n))
            rec={"name":name,"input":cfg,"order":N,"offdiagonal_probe":qoff,"full_largest_cluster_states":fd,"compact_largest_cluster_states":sd,"full_seconds":times[0],"compact_seconds":times[1],"coefficient_checks":checks-start_checks,"reference_series":full["series"],"exact_chain_checked":cfg["model"]["dimension"]==1,"passed":True}
            records.append(rec)
            print(json.dumps({k:rec[k] for k in ["name","coefficient_checks","full_largest_cluster_states","compact_largest_cluster_states"]}),flush=True)
        for name,cfg in reject_cases():
            if selected and name not in selected:continue
            outcomes=[]
            for flag in [False,True]:
                c=copy.deepcopy(cfg);c["limits"]["compact_states"]=flag;path.write_text(json.dumps(c))
                r=subprocess.run([str(binary),"run",str(path)],text=True,capture_output=True)
                assert r.returncode and ("degenerate" in r.stderr or "unstable" in r.stderr),(name,flag,r.returncode,r.stderr)
                outcomes.append({"compact_states":flag,"exit_code":r.returncode,"stderr":r.stderr.strip()})
            records.append({"name":name,"input":cfg,"expected_reference_rejection":True,"outcomes":outcomes,"passed":True})
            print(json.dumps({"name":name,"both_modes_rejected":True}),flush=True)
    assert records
    return {"schema_version":1,"status":"passed","method":"Full versus popcount-restricted ordered-TFIM finite rectangles; all coefficients. Zero-longitudinal-field chains also compared with exact Jordan-Wigner energy and spontaneous moment Taylor series. Hidden omitted-state reference regressions included.","binary":str(binary),"binary_sha256":hashlib.sha256(binary.read_bytes()).hexdigest(),"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"coefficient_tolerance":"2e-10*(1+abs(reference))","records":records,"total_coefficient_checks":checks,"maximum_error":maximum}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--binary",type=Path,default=ROOT/"build/glc");p.add_argument("--report",type=Path);p.add_argument("--only",action="append")
    a=p.parse_args();result=run(a.binary.resolve(),set(a.only) if a.only else None)
    if a.report:
        with a.report.open("x") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    print(json.dumps({k:result[k] for k in ["status","total_coefficient_checks","maximum_error"]}),flush=True)
if __name__=="__main__":main()
