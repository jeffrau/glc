#!/usr/bin/env python3
"""Compare high-field graph reuse with matrix keys and uncached finite kernels."""
import argparse, copy, hashlib, json, math, subprocess, tempfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def cases():
    for name,order in [('tfim_square',6),('tfim_chain',7),('kitaev_111',5),
                       ('kitaev_111_ground',7),('anisotropic_chain',5),
                       ('tfim_chain_dynamics',5),('kitaev_111_dynamics',4),
                       ('neel_square',4)]:
        cfg=json.loads((ROOT/'examples/native'/f'{name}.json').read_text())
        cfg['expansion']['order']=order
        # Check the serial interaction fallback explicitly.
        if name=='neel_square':
            cfg['expansion']['algorithm']='clusters'
        yield name,cfg,name!='neel_square'
    original=json.loads((ROOT/'examples/native/anisotropic_chain.json').read_text())
    for spin in (1,2,3):
        cfg=copy.deepcopy(original);cfg['model']['sites'][0]['twice_spin']=spin
        cfg['expansion'].update(order=4,excitations=False)
        cfg['model']['sites'][0]['onsite']=[[.07*(i+1) if i==j else 0 for j in range(spin+1)] for i in range(spin+1)]
        cfg['observable']={'kind':'onsite','matrices':[
            [[(.2*i-.1) if i==j else (.13 if abs(i-j)==1 else 0) for j in range(spin+1)] for i in range(spin+1)],
            [[.3,[.1,.2]],[[.1,-.2],-.2]]]}
        yield f'mixed_spin_{spin}_onsite_probe',cfg,True
        cfg=copy.deepcopy(cfg)
        for bond in cfg['model']['bonds']:
            bond['a'],bond['b']=bond['b'],bond['a'];bond['delta']=[-x for x in bond['delta']]
            bond['J']=[list(row) for row in zip(*bond['J'])]
        yield f'mixed_spin_{spin}_reversed_bonds',cfg,True
    for kind in ('bond_probe','no_probe','tiny_cache'):
        cfg=copy.deepcopy(original);cfg['expansion'].update(order=4,excitations=False)
        if kind=='bond_probe':cfg['observable']={'kind':'bond','bond_indices':[0],'tensor':[[.3,.1,0],[.2,-.1,0],[0,0,.5]]}
        if kind=='no_probe':cfg.pop('observable')
        if kind=='tiny_cache':cfg.setdefault('limits',{})['kernel_cache_bytes']=1
        yield kind,cfg,kind!='bond_probe' and kind!='tiny_cache'

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--binary',type=Path,default=ROOT/'build/glc');parser.add_argument('--report',type=Path);args=parser.parse_args();binary=args.binary.resolve();records=[]
    with tempfile.TemporaryDirectory(prefix='glc-hf-graphs-') as directory:
        for name,cfg,eligible in cases():
            cfg.setdefault('limits',{}).update(max_states=4096,max_clusters=1000000)
            baseline=None
            for mode in ('matrix','graph','uncached'):
                inp=copy.deepcopy(cfg);inp['limits']['high_field_graphs']=mode=='graph'
                if mode=='uncached':inp['limits']['kernel_cache_bytes']=0
                p=Path(directory)/'input.json';p.write_text(json.dumps(inp));start=time.monotonic()
                proc=subprocess.run([str(binary),'run',str(p)],text=True,capture_output=True)
                if proc.returncode:raise RuntimeError(f'{name}/{mode}: {proc.stderr}')
                d=json.loads(proc.stdout);checks=0;worst=0.
                def compare(a,b):
                    nonlocal checks,worst
                    if isinstance(a,dict):
                        assert a.keys()==b.keys(),name
                        for k in a:compare(a[k],b[k])
                    elif isinstance(a,list):
                        assert len(a)==len(b),name
                        for x,y in zip(a,b):compare(x,y)
                    elif isinstance(a,(int,float)) and not isinstance(a,bool):
                        e=abs(a-b);checks+=1;worst=max(worst,e);assert math.isfinite(e) and e<=2e-12*(1+abs(a)),(name,mode,a,b)
                    else:assert a==b,(name,mode,a,b)
                if baseline is None:baseline=d
                for k in ['series','hopping','bands','transitions','cluster_count','clusters_pruned']:
                    if k in baseline:compare(baseline[k],d[k])
                assert d['high_field_graphs']==(mode=='graph' and eligible),(name,mode,d['high_field_graphs'],eligible)
                row=dict(model=name,mode=mode,status='passed',elapsed_seconds=time.monotonic()-start,checks=checks,maximum_error=worst,kernel_cache=d['kernel_cache']);records.append(row);print(json.dumps(row),flush=True)
    report=dict(status='passed',binary=str(binary),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),cases=len(records)//3,runs=len(records),checks=sum(r['checks'] for r in records),maximum_error=max(r['maximum_error'] for r in records),records=records)
    if args.report:args.report.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
