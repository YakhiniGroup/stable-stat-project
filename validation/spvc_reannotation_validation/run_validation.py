#!/usr/bin/env python3
"""Held-out annotation validation; protocol.json must be fixed before running."""
from pathlib import Path
import argparse,csv,hashlib,json,platform,time
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import scipy
from scipy import special,stats

ROOT=Path(__file__).resolve().parent
PREP=ROOT/'prepared'
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
SEED=2026110103
ALPHA=.05
MODELS=('full','classmean','uniform','shuffle')
NAMES=('airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck')
FEATURES=('brightness','contrast','edge_energy')

def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED,*keys]))

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')

def prepare(x):
    n=len(x)
    a=stats.rankdata(x,axis=0,method='average')-(n+1)/2
    xc=x-x.mean(axis=0)
    return dict(n=n,a=a,xc=xc,ass=np.sum(a*a,axis=0),xss=np.sum(xc*xc,axis=0),features=np.column_stack((np.ones(n),a,xc)))

def tests(moments,p):
    m=np.atleast_2d(moments)
    n=p['n'];n1=m[:,0,None];n0=n-n1
    valid=(n1>0)&(n0>0)
    with np.errstate(divide='ignore',invalid='ignore'):
        variance=n1*n0*p['ass']/(n*(n-1))
        pw=2*special.ndtr(-np.abs(m[:,1:4])/np.sqrt(variance))
        invn=1/n1+1/n0
        within=p['xss']-m[:,4:7]**2*invn
        if np.any(np.where(valid,within,0)<-1e-10*np.maximum(p['xss'],1)):
            raise ArithmeticError('Negative within-class sum of squares')
        within=np.maximum(within,0)
        tt=m[:,4:7]*np.sqrt(invn*(n-2)/within)
        pt=2*special.stdtr(n-2,-np.abs(tt))
    return np.where(valid,pw,np.nan),np.where(valid,pt,np.nan)

def counts_of_events(pvalues):
    return np.sum(pvalues<=ALPHA,axis=0),np.sum(~np.isfinite(pvalues),axis=0)

def compare_models(p,y,q,theta_b,k,random,truth_random,batch=512):
    base=y@p['features']
    weights=(1-2*y)[:,None]*p['features']
    mask0=np.flatnonzero(y==0);mask1=np.flatnonzero(y==1)
    qclass=np.where(y==0,q[mask0].mean(),q[mask1].mean())
    result={model:np.zeros((2,3),dtype=np.int64) for model in (*MODELS,'target')}
    invalid={model:np.zeros((2,3),dtype=np.int64) for model in (*MODELS,'target')}
    for start in range(0,k,batch):
        size=min(batch,k-start)
        uniforms=random.random((size,p['n']),dtype=np.float32)
        full=uniforms<q
        shuffled=np.empty_like(full)
        shuffled[:,mask0]=random.permuted(full[:,mask0],axis=1)
        shuffled[:,mask1]=random.permuted(full[:,mask1],axis=1)
        np.testing.assert_array_equal(full[:,mask0].sum(axis=1),shuffled[:,mask0].sum(axis=1))
        np.testing.assert_array_equal(full[:,mask1].sum(axis=1),shuffled[:,mask1].sum(axis=1))
        flips={'full':full,'classmean':uniforms<qclass,'uniform':uniforms<q.mean(),'shuffle':shuffled}
        for model,f in flips.items():
            moments=base+f.astype(np.float64)@weights
            for test,pv in enumerate(tests(moments,p)):
                success,undefined=counts_of_events(pv)
                result[model][test]+=success
                invalid[model][test]+=undefined
        newlabels=(truth_random.random((size,p['n']),dtype=np.float32)<theta_b).astype(np.float64)
        for test,pv in enumerate(tests(newlabels@p['features'],p)):
            success,undefined=counts_of_events(pv)
            result['target'][test]+=success
            invalid['target'][test]+=undefined
    return result,invalid

def target_wrs(p,theta,k,random,batch=512):
    count=np.zeros(3,dtype=np.int64)
    f=p['features'][:,:4]
    n=p['n']
    for start in range(0,k,batch):
        size=min(batch,k-start)
        labels=(random.random((size,n),dtype=np.float32)<theta).astype(np.float64)
        m=labels@f
        n1=m[:,0,None];n0=n-n1
        with np.errstate(divide='ignore',invalid='ignore'):
            v=n1*n0*p['ass']/(n*(n-1))
            pv=2*special.ndtr(-np.abs(m[:,1:4])/np.sqrt(v))
        count+=np.sum(((n1>0)&(n0>0))&(pv<=ALPHA),axis=0)
    return count/k

def load_split(split):
    design=np.load(PREP/f'split_{split}'/'design.npz')
    b=pd.read_csv(PREP/f'split_{split}'/'heldout_b.csv')
    cb=np.zeros((10000,10),dtype=np.int32)
    np.add.at(cb,(b.item.to_numpy(),b.chosen_label.to_numpy()),1)
    theta_b=np.divide(cb,cb.sum(axis=1,keepdims=True),out=np.zeros_like(cb,dtype=float),where=cb.sum(axis=1,keepdims=True)>0)
    return design,b,theta_b

def kernel_checks():
    random=rng(99)
    max_error=0.;comparisons=0
    for n in (17,50,250):
        x=random.normal(size=(n,3));x[:,1]=np.round(x[:,1],0)
        p=prepare(x)
        for count in (3,n//2,n-3):
            for _ in range(4):
                y=np.zeros(n,dtype=np.int64);y[random.choice(n,count,replace=False)]=1
                pw,pt=tests(y@p['features'],p)
                for j in range(3):
                    rw=stats.mannwhitneyu(x[y==1,j],x[y==0,j],alternative='two-sided',method='asymptotic',use_continuity=False).pvalue
                    rt=stats.ttest_ind(x[y==1,j],x[y==0,j],equal_var=True).pvalue
                    np.testing.assert_allclose([pw[0,j],pt[0,j]],[rw,rt],atol=1e-12,rtol=1e-10)
                    max_error=max(max_error,abs(pw[0,j]-rw),abs(pt[0,j]-rt));comparisons+=1
    write_json(OUT/'kernel_checks.json',dict(comparisons_per_test=comparisons,max_absolute_error=float(max_error)))
    print('Kernel checks passed',comparisons,'comparisons per test',flush=True)

def main_study():
    kernel_checks()
    started=time.monotonic()
    write_json(OUT/'execution_manifest.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,completed=False))
    xall=np.load(PREP/'features.npz')['features']
    fields=['split','n','block','cohort','task','task_name','feature','test','p_original','n1','k',*MODELS,'target',*[f'invalid_{m}' for m in (*MODELS,'target')],'mean_q_0','mean_q_1','expected_flips_0_to_1','expected_flips_1_to_0','q_above_half','allocation_shift_z']
    exclusions=[];item_accuracy=[]
    with (OUT/'predictions.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for split in range(5):
            design,b,theta_b=load_split(split)
            theta_a=design['theta_a'];yall=design['reference'];blocks=design['blocks']
            used=blocks.ravel();bb=b[b.item.isin(used)]
            ii=bb.item.to_numpy();cc=bb.chosen_label.to_numpy()
            item_accuracy.append(dict(split=split,annotations=len(bb),categorical_logloss=float(-np.log(theta_a[ii,cc]).mean()),categorical_brier=float((np.sum(theta_a[ii]**2,axis=1)-2*theta_a[ii,cc]+1).mean()),predicted_mismatch_rate=float(np.mean(1-theta_a[used,yall[used]])),heldout_mismatch_rate_item_weighted=float(np.mean(1-theta_b[used,yall[used]]))))
            sizes=(250,100,500) if split==0 else (250,)
            for n in sizes:
                k=10000 if split==0 and n==250 else 5000
                for block_id,block in enumerate(blocks):
                    for sub,items in enumerate(np.split(block,500//n)):
                        cohort=block_id*(500//n)+sub
                        p=prepare(xall[items])
                        for task in range(10):
                            y=(yall[items]==task).astype(np.int64)
                            n1=int(y.sum())
                            if min(n1,n-n1)<5:
                                exclusions.append(dict(split=split,n=n,cohort=cohort,task=task,n1=n1,reason='reference_class_count_below_5'))
                                continue
                            q=np.where(y==0,theta_a[items,task],1-theta_a[items,task])
                            pw,pt=tests(y@p['features'],p)
                            result,invalid=compare_models(p,y,q,theta_b[items,task],k,rng(10,split,n,cohort,task),rng(11,split,n,cohort,task))
                            q0=float(q[y==0].mean());q1=float(q[y==1].mean())
                            qc=np.where(y==0,q0,q1)
                            v0=n1*(n-n1)*p['ass']/(n*(n-1))
                            allocation=np.sum(((1-2*y)*(q-qc))[:,None]*p['a'],axis=0)/np.sqrt(v0)
                            for test_index,test in enumerate(('wrs','t')):
                                for j,feature in enumerate(FEATURES):
                                    row=dict(split=split,n=n,block=block_id,cohort=cohort,task=task,task_name=NAMES[task],feature=feature,test=test,p_original=float((pw,pt)[test_index][0,j]),n1=n1,k=k,mean_q_0=q0,mean_q_1=q1,expected_flips_0_to_1=q0*(n-n1),expected_flips_1_to_0=q1*n1,q_above_half=int(np.sum(q>.5)),allocation_shift_z=float(allocation[j]))
                                    for model in (*MODELS,'target'):
                                        row[model]=float(result[model][test_index,j]/k)
                                        row[f'invalid_{model}']=int(invalid[model][test_index,j])
                                    writer.writerow(row)
                    handle.flush()
                    if (block_id+1)%4==0:
                        print(f'Split {split}, N={n}, block {block_id+1}/{len(blocks)}; elapsed {time.monotonic()-started:.1f}s',flush=True)
    pd.DataFrame(exclusions).to_csv(OUT/'exclusions.csv',index=False)
    write_json(OUT/'item_probability_accuracy.json',item_accuracy)
    write_json(OUT/'run_metadata.json',dict(completed=True,elapsed_seconds=time.monotonic()-started,protocol_sha256=hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()))
    manifest=json.loads((OUT/'execution_manifest.json').read_text());manifest['completed']=True
    write_json(OUT/'execution_manifest.json',manifest)

def worker_bootstrap(replicates=200,k=2000):
    design,b,theta_b=load_split(0)
    xall=np.load(PREP/'features.npz')['features']
    df=pd.read_csv(OUT/'predictions.csv')
    df=df[(df.split==0)&(df.n==250)&(df.test=='wrs')].copy()
    cases=[]
    for (cohort,task),group in df.groupby(['cohort','task']):
        group=group.set_index('feature').loc[list(FEATURES)]
        eligible=group.p_original.to_numpy()<=ALPHA
        if not eligible.any():continue
        block=int(cohort)//2;sub=int(cohort)%2
        items=design['blocks'][block,sub*250:(sub+1)*250]
        predictions=group[list(MODELS)].to_numpy()
        correction=predictions*(1-predictions)/(group.k.to_numpy()[:,None]-1)
        cases.append(dict(cohort=int(cohort),task=int(task),items=items,prepared=prepare(xall[items]),eligible=eligible,predictions=predictions,correction=correction))
    workers=np.sort(b.annotator_id.unique())
    worker_index=np.searchsorted(workers,b.annotator_id.to_numpy())
    item=b.item.to_numpy();label=b.chosen_label.to_numpy()
    cohort_n=int(df.cohort.max()+1)
    fields=['replicate','eligible_analyses_weighted',*[f'brier_{m}' for m in MODELS],*[f'gain_{m}' for m in MODELS if m!='full']]
    started=time.monotonic()
    with (OUT/'worker_bootstrap.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for rep in range(replicates):
            random=rng(30,rep)
            # Positive multiplier weights preserve finite coverage for every item.
            weights=random.exponential(size=len(workers))
            counts=np.zeros((10000,10))
            np.add.at(counts,(item,label),weights[worker_index])
            totals=counts.sum(axis=1,keepdims=True)
            theta=np.divide(counts,totals,out=np.zeros_like(counts),where=totals>0)
            cohort_weights=np.bincount(random.integers(cohort_n,size=cohort_n),minlength=cohort_n)
            scores=np.zeros(len(MODELS));denom=0
            for case in cases:
                w=int(cohort_weights[case['cohort']])
                if not w:continue
                target=target_wrs(case['prepared'],theta[case['items'],case['task']],k,rng(31,rep,case['cohort'],case['task']))
                r=case['predictions'];t=target[:,None]
                losses=r*r-2*r*t+t-case['correction']
                selected=case['eligible']
                scores+=w*losses[selected].sum(axis=0)
                denom+=w*int(selected.sum())
            scores/=denom
            row={'replicate':rep,'eligible_analyses_weighted':denom}
            for j,m in enumerate(MODELS):row[f'brier_{m}']=float(scores[j])
            for j,m in enumerate(MODELS[1:],1):row[f'gain_{m}']=float(scores[j]-scores[0])
            writer.writerow(row)
            if (rep+1)%20==0:
                handle.flush();print(f'Worker/cohort bootstrap {rep+1}/{replicates}; elapsed {time.monotonic()-started:.1f}s',flush=True)
    boot=pd.read_csv(OUT/'worker_bootstrap.csv')
    summary={'replicates':replicates,'inner_draws':k,'scope':'Conditional on observed reference labels, measurements and fitted A model; combines held-out worker multiplier weights with cohort cluster resampling','comparisons':{}}
    primary=df[df.p_original<=ALPHA]
    for m in MODELS[1:]:
        r=primary[m].to_numpy();rf=primary.full.to_numpy();t=primary.target.to_numpy();kk=primary.k.to_numpy()
        gain=np.mean(r*r-rf*rf-2*t*(r-rf)-(r*(1-r)-rf*(1-rf))/(kk-1))
        summary['comparisons'][m]=dict(mean_gain=float(gain),bootstrap_mean=float(boot[f'gain_{m}'].mean()),interval_95=np.quantile(boot[f'gain_{m}'],[.025,.975]).tolist())
    write_json(OUT/'worker_bootstrap_summary.json',summary)
    print(json.dumps(summary),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['main','check','bootstrap'],default='main')
    parser.add_argument('--bootstrap-replicates',type=int,default=200)
    parser.add_argument('--bootstrap-k',type=int,default=2000)
    args=parser.parse_args()
    if args.mode=='check':kernel_checks()
    elif args.mode=='main':main_study()
    else:worker_bootstrap(args.bootstrap_replicates,args.bootstrap_k)

if __name__=='__main__':main()
