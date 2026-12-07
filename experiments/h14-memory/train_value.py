"""Fit paired rollout returns on train_fit houses and select strength via held-house predictions."""
import argparse
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
import networkx as nx
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

from value_head import ForkHead, INPUT_DIM, BASE_DIM, MEMORY_DIM, memory_features

EPOCHS = (6, 12, 24)
GAINS = (4., 8., 16., 32.)
SEED = 806071


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, data):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    os.replace(temp,path)


@lru_cache(maxsize=8)
def native_poses(directory, iid):
    with gzip.open(directory / f'{iid}.json.gz', 'rt') as f:
        return json.load(f)['poses']


def native_context(record, source):
    # Replay acquired directed edges up to this state. A previously photographed
    # virtual node does not move the physical platform. No outcomes enter this replay.
    photos, seen = {}, nx.DiGraph()
    poses = native_poses(source.parent/'native-forks', record['iid'])[:record['step']+1]
    physical = poses[0]['vp']
    for row in poses:
        vp = row['vp']
        if vp not in photos:
            photos[vp] = True
            physical = vp
            for c in row['cand']:
                seen.add_edge(vp,c['viewpointId'],weight=math.dist(row['position'],c['position']))
    assert poses[-1]['vp'] == record['vp']
    return memory_features(record['nodes'], record['vp'], SimpleNamespace(graph=seen,photos=photos), physical)


def read_data(paths):
    records = []
    for path in paths:
        with gzip.open(path,'rt') as f:
            for record in map(json.loads,f):
                nodes = record['nodes']
                x = np.asarray(record['features'],dtype=np.float32)
                context = record.get('memory_features')
                if context is None and path.name == 'native-forks.jsonl.gz':
                    context = native_context(record, path)
                if context is None:
                    context = np.zeros((len(nodes), MEMORY_DIM))
                context = np.asarray(context, dtype=np.float32)
                assert x.shape==(len(nodes), BASE_DIM) and context.shape==(len(nodes), MEMORY_DIM)
                x = np.concatenate([x,context],axis=1)
                assert x.shape==(len(nodes),INPUT_DIM) and len(set(nodes))==len(nodes) and None in nodes
                outcomes = record['outcomes']
                assert len(outcomes) >= 2 and len({y['node'] for y in outcomes})==len(outcomes)
                for arm in outcomes:
                    assert arm['node'] in nodes and arm['success'] in (1,0) and 0 <= arm['spl'] <= arm['success']+1e-7
                records.append(dict(record=record,x=x,source=path.name))
    return records


def training_arrays(rows, device):
    data = []
    for row in rows:
        r = row['record']
        info=[]
        for arm in r['outcomes']:
            idx = r['nodes'].index(arm['node'])
            info.append((row['x'][idx],arm['success'],arm['spl']))
        size = math.comb(len(info),2)
        for left,right in itertools.combinations(info,2):
            data.append(([left[0],right[0]], [left[1],right[1]], [left[2],right[2]], 1/size))
    x,s,y,w=zip(*data)
    return tuple(torch.from_numpy(np.asarray(obj,dtype=np.float32)).to(device) for obj in (x,s,y,w))


def restore_rng(state):
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])


def evaluate(model, rows, gains, device):
    result = {str(g):[0,0,0.,0,0,0.] for g in gains}
    # Evaluate candidate comparison only when one branch is the full native H14 MOVE and both have outcomes.
    model.eval()
    with torch.inference_mode():
        for row in rows:
            rec = row['record']
            nodes, x = rec['nodes'], row['x']
            native_index = int(np.argmax(x[:,1]))
            native = nodes[native_index]
            arms = {arm['node']:arm for arm in rec['outcomes']}
            if native is None or native not in arms:
                continue
            options = [i for i,n in enumerate(nodes) if n is not None and n in arms and x[i,1]*4 >= -3.]
            if len(options)<2:
                continue
            values = model(torch.tensor(x,device=device)).sigmoid().prod(-1).tolist()
            for gain in gains:
                i = max(options,key=lambda k: 4*x[k,1] + gain*values[k])
                arm, base = arms[nodes[i]],arms[native]
                stats = result[str(gain)]
                stats[0]+=1;stats[1]+=arm['success'];stats[2]+=arm['spl']
                stats[3]+=int(i!=native_index);stats[4]+=base['success'];stats[5]+=base['spl']
    return result


def run(rows, held, epoch_count, folder, identity, seed, device):
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    model=ForkHead().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    x,s,y,weight=training_arrays(rows,device)
    pointer=folder/'latest.json'
    trace=[]; curves={}; completed=0
    if pointer.exists():
        receipt=json.loads(pointer.read_text())
        path=folder/receipt['file']
        if sha(path)!=receipt['sha256']: raise ValueError('Invalid resume checkpoint digest')
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if saved['identity']!=identity or saved['seed']!=seed: raise ValueError('Different run cannot resume')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved)
        completed=saved['epoch'];trace=saved['history'];curves=saved['held_evaluation']
    for epoch in range(completed+1,epoch_count+1):
        model.train()
        losses=[]
        for idx in torch.randperm(len(x)).split(64):
            ii=idx.to(device)
            out=model(x[ii]);p=out.sigmoid();u=p.prod(-1)
            ss,yy=s[ii],y[ii]
            success_loss=F.binary_cross_entropy_with_logits(out[:,:,0],ss,reduction='none').mean(1)
            efficiency_loss=((p[:,:,1]-yy).square()*ss).sum(1)/ss.sum(1).clamp(min=1)
            diff=yy[:,0]-yy[:,1]
            pair_loss=F.binary_cross_entropy_with_logits(6*(u[:,0]-u[:,1]),(diff>0).float(),reduction='none')*diff.abs()
            loss=((success_loss+efficiency_loss+pair_loss)*weight[ii]).sum()/weight[ii].sum()
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
            losses.append(float(loss))
        trace.append(float(np.mean(losses)))
        if held and epoch in EPOCHS:
            curves[str(epoch)]=evaluate(model,held,GAINS,device)
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,history=trace,
                   held_evaluation=curves,identity=identity,seed=seed,python_rng=random.getstate(),
                   numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
        path=folder/f'epoch-{epoch:02d}.pt'
        partial=path.with_suffix('.partial')
        torch.save(state,partial)
        check=torch.load(partial,map_location='cpu',weights_only=False)
        assert check['identity']==identity and check['epoch']==epoch
        os.replace(partial,path)
        atomic_json(pointer,dict(file=path.name,sha256=sha(path)))
    return curves,folder/f'epoch-{epoch_count:02d}.pt'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',nargs='+',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--original',type=Path,required=True,help='Frozen 4060 target806 root')
    args=parser.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    device=torch.device('cuda:0')
    assert '4060' in torch.cuda.get_device_name(device)
    rows=read_data(args.data)
    roster=json.loads((args.original/'semantic/train_fit/identity.json').read_text())
    assert roster['split']=='train_fit'
    src_ids = {p.name:sha(p) for p in args.data}
    native_manifests = [p.parent/'native-forks/complete.json' for p in args.data if p.name=='native-forks.jsonl.gz']
    for manifest in native_manifests:
        source = json.loads(manifest.read_text())
        assert source['split']=='train_fit' and all(sha(manifest.parent/name)==digest for name,digest in source['files'].items())
        src_ids['native-poses-manifest'] = sha(manifest)
    base_config=args.original/'scalevln/config-h14-alone.json'
    identity=dict(assets=src_ids,base=sha(base_config),
                  head_code=sha(Path(__file__).with_name('value_head.py')),train_code=sha(Path(__file__)),input_dim=INPUT_DIM,
                  epochs_grid=EPOCHS,gains_grid=GAINS,temperature=6,learning_rate=.0015,seed=SEED,
                  cuda_name=torch.cuda.get_device_name(device))
    houses=sorted({r['record']['scan'] for r in rows},key=lambda h:hashlib.sha256(('fork806|'+h).encode()).digest())
    assert set(houses)<=set(roster['tours']) and len(houses)>=5
    held_houses=[houses[i::5] for i in range(5)]
    cv={}
    for fold,h in enumerate(held_houses):
        train=[r for r in rows if r['record']['scan'] not in h]
        held=[r for r in rows if r['record']['scan'] in h]
        curves,_=run(train,held,max(EPOCHS),args.out/f'cv-{fold}',identity,SEED+fold,device)
        for epoch,scores in curves.items():
            for gain,group in scores.items():
                key=(int(epoch),float(gain))
                cv[key]=cv.get(key,np.zeros(6))+np.array(group)
    # Select highest empirical SPL among heads preserving the most protected SR.
    # Gain grid excludes zero to actually evaluate an enabled head downstream.
    def rank(key):
        n,ns,us,changes,bs,bv=cv[key]
        return (min(0,ns-bs), (us-bv)/max(1,n), ns-bs, -key[1], -key[0])
    epoch,gain=max(cv,key=rank)
    _,path=run(rows,[],epoch,args.out/'all-houses',identity,SEED+5,device)
    state=torch.load(path,map_location='cpu',weights_only=False)
    state['gain']=gain
    state['base_assets']=json.loads(base_config.read_text())['external_assets']
    state['fold_houses']=held_houses
    report=dict(identity=identity,held_houses=held_houses,states=len(rows),actions=sum(len(r['record']['outcomes']) for r in rows),
                sources=dict(Counter(r['source'] for r in rows)),houses=len(houses),selected_epoch=epoch,gain=gain,
                parameter_count=sum(p.numel() for p in ForkHead().parameters()),
                cv_columns=['eligible_pairs','selected_successes','selected_spl_sum','changed_moves','native_successes','native_spl_sum'],
                cv={f'{ep}/{g}':v.tolist() for (ep,g),v in cv.items()},final_loss=state['history'],
                identity_note='All labels are terminal outcomes from train_fit fork continuations. Inputs use native H14 only. Epoch/gain selected in five house-held-out folds.')
    final=args.out/'head.pt'
    if final.is_file():
        frozen=json.loads((args.out/'fit.json').read_text())
        assert frozen['checkpoint_sha256']==sha(final) and frozen['identity']['assets']==src_ids
    else:
        partial=args.out/'head.partial'
        torch.save(state,partial)
        check=torch.load(partial,map_location='cpu',weights_only=False)
        assert check['gain']==gain and check['identity']==identity and check['epoch']==epoch
        os.replace(partial,final)
        report['checkpoint_sha256']=sha(final)
        atomic_json(args.out/'fit.json',report)
    print('Frozen',len(rows),len(houses),epoch,gain,sha(final),flush=True)
if __name__=='__main__':main()
