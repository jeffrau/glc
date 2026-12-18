#!/usr/bin/env python3
"""Compare exact affine-reference observables with full expectation recursions."""
import argparse,copy,hashlib,json,math,subprocess,tempfile,time
from pathlib import Path
from check_high_field_graphs import cases as prior_cases
ROOT=Path(__file__).resolve().parents[1]
def cases():
    eligible={'tfim_square','tfim_chain','kitaev_111','kitaev_111_ground','tfim_chain_dynamics','kitaev_111_dynamics'}
    for name,cfg,_ in prior_cases():yield name,cfg,name in eligible
    cfg=json.loads((ROOT/'examples/native/spin_one_multilevel.json').read_text())
    cfg['expansion']['order']=3;cfg['model']['field']=[0,0,0]
    cfg['model']['sites'][0]['onsite']=[[0,[0,.125],0],[[0,-.125],1,.25],[0,.25,3]]
    cfg['model']['sites'][1]['onsite']=[[.25,.125,0],[.125,1.5,[0,.125]],[0,[0,-.125],3.5]]
    def affine(matrix):
        return [[([v[0]/2,v[1]/2] if isinstance(v,list) else v/2+(0.25 if i==j else 0)) for j,v in enumerate(row)] for i,row in enumerate(matrix)]
    cfg['observable']={'kind':'onsite','matrices':[affine(s['onsite']) for s in cfg['model']['sites']]}
    yield 'complex_spin_one_all_levels',cfg,True
    cfg=copy.deepcopy(cfg);cfg['observable']['matrices']=[[[1 if i==j else 0 for j in range(3)] for i in range(3)] for _ in range(2)]
    yield 'constant_probe_all_levels',cfg,True

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--binary',type=Path,default=ROOT/'build/glc');p.add_argument('--reference-binary',type=Path);p.add_argument('--report',type=Path)
    p.add_argument('--no-symmetry', action='store_true', help='Use translation classes only')
    p.add_argument('--serial', action='store_true', help='Only test one worker')
    a=p.parse_args();exe=a.binary.resolve();records=[]
    workers = [1] if a.serial else [1, 4]
    with tempfile.TemporaryDirectory(prefix='glc-affine-observable-') as directory:
        path=Path(directory)/'input.json'
        def run(cfg,binary):
            path.write_text(json.dumps(cfg));t=time.monotonic();proc=subprocess.run([str(binary),'run',str(path)],capture_output=True,text=True)
            if proc.returncode:raise RuntimeError(proc.stderr)
            return json.loads(proc.stdout),time.monotonic()-t
        for name,cfg,eligible in cases():
            cfg=copy.deepcopy(cfg);cfg.setdefault('limits',{}).update(max_states=4096,max_clusters=1000000,threads=1,reference_observable_identity=False)
            if a.no_symmetry:
                cfg.setdefault('symmetry', {})['enabled'] = False
            baseline,_=run(cfg,a.reference_binary.resolve() if a.reference_binary else exe)
            for flag,threads in [(x,y) for x in [False,True] for y in workers]:
                inp=copy.deepcopy(cfg);inp['limits'].update(reference_observable_identity=flag,threads=threads);d,elapsed=run(inp,exe);checks=0;worst=0.
                def compare(got,want):
                    nonlocal checks,worst
                    if isinstance(want,dict):
                        assert got.keys()==want.keys(),(name,got.keys(),want.keys())
                        for k in want:compare(got[k],want[k])
                    elif isinstance(want,list):
                        assert len(got)==len(want),name
                        for g,w in zip(got,want):compare(g,w)
                    elif isinstance(want,(int,float)) and not isinstance(want,bool):
                        e=abs(got-want);checks+=1;worst=max(worst,e);assert math.isfinite(e) and e<=2e-12*(1+abs(want)),(name,flag,threads,got,want)
                    else:assert got==want,(name,got,want)
                for k in ['series','hopping','bands','transitions']:
                    if k in baseline:compare(d[k],baseline[k])
                if 'dynamics' in baseline:
                    x=copy.deepcopy(d['dynamics']);y=copy.deepcopy(baseline['dynamics']);x.pop('worker_threads',None);y.pop('worker_threads',None);compare(x,y)
                assert d['observable_from_reference_energy']==(flag and eligible),(name,flag,eligible,d.get('reference_observable_factor'))
                row=dict(model=name,enabled=flag,threads=threads,eligible=eligible,checks=checks,maximum_error=worst,elapsed_seconds=elapsed);records.append(row);print(json.dumps(row),flush=True)
    out=dict(status='passed',binary=str(exe),binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),runs=len(records),checks=sum(r['checks'] for r in records),maximum_error=max(r['maximum_error'] for r in records),records=records)
    if a.reference_binary:out['reference_binary']=str(a.reference_binary.resolve());out['reference_sha256']=hashlib.sha256(a.reference_binary.read_bytes()).hexdigest()
    if a.report:a.report.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
