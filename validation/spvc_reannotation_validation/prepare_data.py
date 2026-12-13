#!/usr/bin/env python3
"""Prepare fixed features, worker splits and A estimates without evaluating B labels."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'_dependencies'))
import io,json,zipfile,hashlib
import numpy as np
import pandas as pd
from PIL import Image

SEED=2026110103
DATA=ROOT/'data'
OUT=ROOT/'prepared'
OUT.mkdir(exist_ok=True)

def rng(*key):
    return np.random.default_rng(np.random.SeedSequence([SEED,*key]))

def read_annotations():
    with zipfile.ZipFile(DATA/'cifar10h-raw.zip') as z:
        with z.open('cifar10h-raw.csv') as handle:
            frame=pd.read_csv(handle)
    frame=frame.rename(columns={'cifar10_test_test_idx':'item','cifar10_test_set_idx':'item'})
    frame=frame.loc[(frame.is_attn_check==0)&frame.item.between(0,9999)].copy()
    assert frame.chosen_label.between(0,9).all()
    assert not frame.duplicated(['annotator_id','item']).any()
    return frame

def count_labels(frame):
    counts=np.zeros((10000,10),dtype=np.int32)
    np.add.at(counts,(frame.item.to_numpy(),frame.chosen_label.to_numpy()),1)
    return counts

def extract_features():
    path=DATA/'cifar10-test.parquet'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de'
    images=pd.read_parquet(path)
    assert len(images)==10000
    features=np.empty((10000,3))
    image_column='img' if 'img' in images else 'image'
    for i,entry in enumerate(images[image_column]):
        im=np.asarray(Image.open(io.BytesIO(entry['bytes'])).convert('RGB'),dtype=np.float64)
        assert im.shape==(32,32,3)
        intensity=im.mean(axis=2)/255.0
        features[i]=[intensity.mean(),intensity.std(),np.sqrt((np.mean(np.diff(intensity,axis=0)**2)+np.mean(np.diff(intensity,axis=1)**2))/2)]
    np.savez_compressed(OUT/'features.npz',features=features,names=np.array(['brightness','contrast','edge_energy']),original_labels=images.label.to_numpy())
    return images.label.to_numpy()

def prepare_split(frame,split):
    workers=np.sort(frame.annotator_id.unique())
    workers=rng(1,split).permutation(workers)
    cut1=int(.2*len(workers));cut2=int(.6*len(workers))
    r_workers,a_workers,b_workers=np.split(workers,[cut1,cut2])
    r=frame[frame.annotator_id.isin(r_workers)]
    a=frame[frame.annotator_id.isin(a_workers)]
    b=frame[frame.annotator_id.isin(b_workers)]
    # Count-only B metadata are permitted for eligibility; no B label outcomes here.
    counts_r=np.bincount(r.item,minlength=10000)
    counts_a=np.bincount(a.item,minlength=10000)
    counts_b=np.bincount(b.item,minlength=10000)
    eligible=np.flatnonzero((counts_r>=1)&(counts_a>=5)&(counts_b>=5))
    shuffled=rng(2).permutation(np.arange(10000))
    development=shuffled[:2000]
    evaluation=np.array([i for i in shuffled[2000:] if i in set(eligible)])
    blocks=evaluation[:len(evaluation)//500*500].reshape(-1,500)
    # A uniformly selected reference-panel response for every available item.
    ordered=r.iloc[rng(3,split).permutation(len(r))].drop_duplicates('item')
    y0=np.full(10000,-1,dtype=np.int16)
    y0[ordered.item]=ordered.chosen_label
    ca=count_labels(a)
    prior=ca[development].sum(axis=0).astype(float)
    prior=prior/prior.sum()
    candidates=np.array([.01,.1,.5,1.,2.,5.])
    loss=np.zeros(candidates.size);denom=0
    folds=np.array_split(rng(4,split).permutation(a_workers),3)
    for held_workers in folds:
        held=a[a.annotator_id.isin(held_workers)&a.item.isin(development)]
        train=a[~a.annotator_id.isin(held_workers)]
        ct=count_labels(train)
        # Prior excludes the held-out A workers for the tuning calculation.
        pi=ct[development].sum(axis=0).astype(float);pi/=pi.sum()
        ii=held.item.to_numpy();cc=held.chosen_label.to_numpy()
        for j,kappa in enumerate(candidates):
            probability=(ct[ii,cc]+kappa*pi[cc])/(ct[ii].sum(axis=1)+kappa)
            loss[j]-=np.log(probability).sum()
        denom+=len(held)
    losses=loss/denom
    kappa=float(candidates[np.argmin(losses)])
    theta=(ca+kappa*prior)/(ca.sum(axis=1,keepdims=True)+kappa)
    sp=OUT/f'split_{split}'
    sp.mkdir(exist_ok=True)
    np.savez_compressed(sp/'design.npz',reference=y0,theta_a=theta,counts_a=ca,counts_r=counts_r,counts_b=counts_b,development=development,blocks=blocks,prior=prior,kappa=kappa,r_workers=r_workers,a_workers=a_workers,b_workers=b_workers)
    # Preserve B untouched for the separately invoked evaluation stage.
    b[['annotator_id','item','chosen_label']].to_csv(sp/'heldout_b.csv',index=False)
    summary=dict(split=split,workers_total=len(workers),reference_workers=len(r_workers),A_workers=len(a_workers),B_workers=len(b_workers),valid_annotations=len(frame),eligible_items=len(eligible),evaluation_items=len(evaluation),used_evaluation_items=int(blocks.size),master_blocks=len(blocks),primary_cohorts=2*len(blocks),selected_kappa=kappa,kappa_grid=candidates.tolist(),development_A_cv_logloss=losses.tolist(),A_votes_per_used_item=np.quantile(counts_a[blocks.ravel()],[0,.25,.5,.75,1]).tolist(),B_votes_per_used_item=np.quantile(counts_b[blocks.ravel()],[0,.25,.5,.75,1]).tolist(),B_label_outcomes_used_for_design=False)
    (sp/'preparation.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

def main():
    frame=read_annotations()
    original=extract_features()
    # Verify item order independently using the reference labels recorded by the authors.
    reference=frame.groupby('item').true_label.first().reindex(range(10000)).to_numpy()
    np.testing.assert_array_equal(original,reference)
    for split in range(5):prepare_split(frame,split)
    (OUT/'preparation_manifest.json').write_text(json.dumps({'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),'image_order_matches_annotation_reference_labels':True,'heldout_outcomes_evaluated':False},indent=2)+'\n')

if __name__=='__main__':main()
