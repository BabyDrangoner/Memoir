"""Benchmark native Memoir batch sizes on matched training tours, then evaluate one batch."""
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
from statistics import mean, median
import subprocess
import sys
import time

import numpy as np
import torch

SCANS=('17DRP5sb8fy','1LXtFkjw3qL','29hnd4uzFmX','2n8kARJN3HM',
       '5q7pvUzZiYa','759xd9YjKW5','7y3sRwLe3Va','82sE5b5pLXE')
MIB=2**20
ROWS=('instr_id','scan','success','oracle_success','spl','nav_error','oracle_error',
      'trajectory_lengths','trajectory_steps','action_steps','nDTW','SDTW','CLS')


def plain(v):
    if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    if isinstance(v,np.ndarray):return plain(v.tolist())
    if isinstance(v,np.generic):return v.item()
    return v


def sha(value):
    return hashlib.sha256(json.dumps(plain(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def seeds(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)


def device():
    props=torch.cuda.get_device_properties(torch.cuda.current_device())
    d=dict(name=props.name,total_memory_mib=props.total_memory/MIB,capability=torch.cuda.get_device_capability(),
           torch=torch.__version__,cuda=torch.version.cuda,threads=torch.get_num_threads())
    try:d['uuid']=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    except (OSError,subprocess.CalledProcessError):d['uuid']=str(getattr(props,'uuid','unreported'))
    return plain(d)


def roster(tours,batches):
    # All compared batches use exactly these same original prefixes, order and scenes.
    count=16 if max(batches)>8 else 8
    result={}
    for i,scan in enumerate(SCANS[:count//2]):
        parts=tours[scan][:2]
        if len(parts)!=2:raise ValueError(f'Incomplete tour pair in {scan}')
        lens=[6+(2*i+j)%8 for j in (0,1)]
        if any(len(t)<n for t,n in zip(parts,lens)):raise ValueError(f'Incomplete benchmark roster in {scan}')
        result[scan]=[list(t[:n]) for n,t in zip(lens,parts)]
    return result


def membership(tours):
    ids=[i for parts in tours.values() for tr in parts for i in tr]
    if len(set(ids))!=len(ids):raise ValueError('Repeated instruction ID in requested tours')
    return set(ids)


def paired(base,other):
    if base.keys()!=other.keys():raise ValueError('Instruction roster changed with batch size')
    return dict(changed_trajectories=sum(base[i]['trajectory']!=other[i]['trajectory'] for i in base),
                changed_endpoints=sum(base[i]['trajectory'][-1][-1]!=other[i]['trajectory'][-1][-1] for i in base),
                rescued=sum(other[i]['success'] and not base[i]['success'] for i in base),
                harmed=sum(base[i]['success'] and not other[i]['success'] for i in base))


def audit(env,pred,raw):
    found={}
    for p in pred:
        i=p['instr_id'];scan,gt=env.gt_trajs[i];g=env.graphs[scan]
        path=[v for seg in p['trajectory'] for v in seg]
        assert i not in found and path[0]==gt[0] and p['gt_path']==gt and p['scan']==scan
        assert all(a==b or g.has_edge(a,b) for a,b in zip(path,path[1:])), i
        dist=env.shortest_distances[scan]
        length=sum(dist[a][b] for a,b in zip(path,path[1:]))
        gtlen=sum(dist[a][b] for a,b in zip(gt,gt[1:]))
        err=dist[path[-1]][gt[-1]]
        near=min(dist[node][gt[-1]] for node in path)
        success=int(err<3.)
        vals=dict(success=success,oracle_success=int(near<3.),spl=success*gtlen/max(length,gtlen,.01),
                  nav_error=err,oracle_error=near,trajectory_lengths=length)
        assert all(math.isclose(raw[i][k],v,abs_tol=1e-6) for k,v in vals.items()),i
        found[i]=dict(trajectory=p['trajectory'],success=bool(success))
    return found


def trial(ctx,dst,tours,batch,split,tag):
    dst.mkdir(parents=True,exist_ok=False)
    ids=membership(tours)
    prep=time.perf_counter()
    env=ctx.environment(split,tours,batch)
    assert env.batch_size==batch and env.num_robots==1 and set(env.gt_trajs)==ids
    main=ctx.install(env,dst)
    seeds(0)
    original=main.rollout
    seen=set()
    count=dict(batches=0,returned=0,padded_slots=0)
    first=None
    last=0.
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    allocated=torch.cuda.memory_allocated()/MIB
    gpu_start=torch.cuda.Event(enable_timing=True)
    gpu_cover=torch.cuda.Event(enable_timing=True)
    gpu_end=torch.cuda.Event(enable_timing=True)

    def traced(*args,**kwargs):
        nonlocal first,last
        rows=original(*args,**kwargs)
        returned=[r['instr_id'] for r in rows]
        assert len(returned)<=batch and set(returned)<=ids and returned
        count['batches']+=1;count['returned']+=len(rows);count['padded_slots']+=batch-len(rows)
        seen.update(returned)
        if first is None and len(seen)==len(ids):
            gpu_cover.record();gpu_cover.synchronize()
            first=dict(wall_s=time.perf_counter()-start,cuda_stream_elapsed_s=gpu_start.elapsed_time(gpu_cover)/1000,**count)
        if time.perf_counter()-last>=15 or first and len(rows) and count['batches']==first['batches']:
            print(f'BATCH_PROGRESS {tag} B{batch} {len(seen)}/{len(ids)} returned={count["returned"]} batches={count["batches"]}',flush=True)
            last=time.perf_counter()
        return rows

    main.rollout=traced
    start=time.perf_counter();gpu_start.record()
    try:
        with torch.no_grad():main.test(use_dropout=False,feedback='argmax',extended_memory=True,iters=None)
        gpu_end.record();torch.cuda.synchronize()
        total=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()/MIB;reserved=torch.cuda.max_memory_reserved()/MIB
        assert first and seen==set(main.results)==ids
        preds=main.get_results();scores,details=env.eval_metrics(preds)
        raw={i:{k:details[k][j] for k in ROWS} for j,i in enumerate(details['instr_id'])}
        assert set(raw)==ids
        ref=audit(env,preds,raw)
        assert abs(100*mean(float(r['success']) for r in ref.values())-scores['sr'])<1e-7
        first.update(duplicates=first['returned']-len(ids),unique_instructions_per_s=len(ids)/first['wall_s'])
        info=dict(tag=tag,split=split,batch=batch,seed=0,n=len(ids),tour_count=sum(map(len,tours.values())),
             tour_order_sha256=sha(list(tours.items())),unique_members_sha256=sha(sorted(ids)),first_coverage=first,
             full_native=dict(wall_s=total,cuda_stream_elapsed_s=gpu_start.elapsed_time(gpu_end)/1000,
                              unique_instructions_per_s=len(ids)/total,duplicates=count['returned']-len(ids),**count),
             allocated_start_mib=allocated,allocated_peak_mib=peak,reserved_peak_mib=reserved,
             prep_s=start-prep,score_audit_s=time.perf_counter()-start-total,
             metrics={k:v for k,v in scores.items() if not k.startswith('fut_')},audit_instructions=len(ref))
        with (dst/'episodes.jsonl').open('x') as f:
            for i,r in raw.items():f.write(json.dumps(plain(r),allow_nan=False)+'\n')
        write(dst/'predictions.json',[{k:r[k] for k in ('instr_id','scan','trajectory','gt_path','gt_length')} for r in preds])
        write(dst/'result.json',info)
        print('BATCH_DONE',tag,batch,round(first['unique_instructions_per_s'],3),round(total,2),round(reserved),flush=True)
        return info,ref
    finally:
        main.rollout=original
        if hasattr(ctx,'release'):ctx.release()


def recover_oom():
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()


def benchmark(ctx,out,batches,repeats):
    work=out/'training'
    work.mkdir(parents=True,exist_ok=False)
    t=roster(ctx.tours('train'),batches)
    warm={s:[tr[:1] for tr in parts] for s,parts in t.items()}
    write(work/'roster.json',t)
    live=set(batches)
    runs={b:[] for b in batches}
    references={b:{} for b in batches}
    errors={}
    for b in batches:
        try:trial(ctx,work/f'warm-b{b}',warm,b,'train','warmup')
        except torch.cuda.OutOfMemoryError:
            if b==2:raise
            errors[b]='CUDA OOM in warmup';live.remove(b)
        if b not in live:recover_oom()
    for r in range(repeats):
        for b in (batches if r%2==0 else list(reversed(batches))):
            if b not in live:continue
            try:
                result,trace=trial(ctx,work/f'rep{r+1}-b{b}',t,b,'train',f'rep{r+1}')
            except torch.cuda.OutOfMemoryError:
                if b==2:raise
                errors[b]=f'CUDA OOM in repeat {r+1}';live.remove(b)
            else:
                runs[b].append(result)
                references[b][r]=trace
            if b not in live:recover_oom()
    rows={}
    for b in sorted(live):
        summary=runs[b]
        rates=[x['first_coverage']['unique_instructions_per_s'] for x in summary]
        rows[b]=dict(throughputs=rates,median_unique_per_s=median(rates),
             median_full_native_unique_per_s=median([x['full_native']['unique_instructions_per_s'] for x in summary]),
             max_reserved_mib=max(x['reserved_peak_mib'] for x in summary),
             median_first_coverage_wall_s=median(x['first_coverage']['wall_s'] for x in summary),
             median_full_native_wall_s=median(x['full_native']['wall_s'] for x in summary),
             full_native_counts=[{k:x['full_native'][k] for k in ('returned','duplicates','padded_slots')} for x in summary],
             train_sr=[x['metrics']['sr'] for x in summary],train_spl=[x['metrics']['spl'] for x in summary],
             batch2_trajectory_comparisons=[paired(references[2][r],references[b][r]) for r in range(repeats)],
             reproducible_within_batch=all(references[b][r]==references[b][0] for r in range(repeats)))
    for b in rows:
        rows[b]['speedup_over_b2']=rows[b]['median_unique_per_s']/rows[2]['median_unique_per_s']
    fastest=max(rows,key=lambda b:(rows[b]['median_unique_per_s'],-b))
    larger=[b for b in rows if b>2]
    selected=max(larger,key=lambda b:(rows[b]['median_unique_per_s'],-b)) if larger else None
    info=dict(batches=batches,metric='fastest successful larger batch by median unique instructions/s through first coverage; tie smaller batch',
              n=len(membership(t)),repeats=repeats,seed=0,errors=errors,per_batch=rows,overall_fastest_batch=fastest,selected_batch=selected)
    write(work/'comparison.json',info)
    for b,r in rows.items():
        print('BATCH_COMPARISON',json.dumps(dict(batch=b,**r),allow_nan=False),flush=True)
    print('BATCH_SELECTED',selected,flush=True)
    return info


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registration(path,out,meta,choice,adapter):
    if not path or not path.is_file():
        raise ValueError('Full validation requires the Mac-issued S0018 registration file')
    if (out/'val_unseen').exists():
        raise FileExistsError('This output already has a full validation run or attempt')
    selected=choice['selected_batch']
    if not selected or selected<=2:
        raise ValueError('The matched benchmark has no successful larger batch')
    receipt=json.loads(path.read_bytes())
    tr=receipt['transport']
    assert receipt['access_id']=='S0018' and len(receipt['registration_sha256'])==len(receipt['budget_sha256'])==64
    expected=dict(runner_model=meta['model'],batch_size=selected,reference_batch_size=2,seed=0,
          horizon=5,max_pairs=10,split='val_unseen',episodes=2349,
          bench_identity_file_sha256=file_sha(out/'identity.json'),train_comparison_file_sha256=file_sha(out/'training/comparison.json'),
          training_roster_file_sha256=file_sha(out/'training/roster.json'),runtime_id=meta['device']['uuid'],
          checkpoint_sha256=meta['adapter_identity']['checkpoint_sha256'])
    assert all(tr.get(k)==v for k,v in expected.items()),{k:(tr.get(k),v) for k,v in expected.items() if tr.get(k)!=v}
    assert receipt['request']['checkpoint_sha256']==tr['checkpoint_sha256']
    assert tr['sources']=={Path(__file__).name:file_sha(Path(__file__)),adapter.name:file_sha(adapter)}
    return dict(access_id=receipt['access_id'],registration_sha256=receipt['registration_sha256'],
                registration_file_sha256=file_sha(path),checkpoint_sha256=tr['checkpoint_sha256'])


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--adapter-file',type=Path,required=True)
    cli.add_argument('--model',choices=['author','u03'],required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--mode',choices=['benchmark','evaluate'],default='benchmark')
    cli.add_argument('--registration-file',type=Path)
    cli.add_argument('--batches',nargs='+',type=int,default=[2,4,8])
    cli.add_argument('--repeats',type=int,default=2)
    args=cli.parse_args()
    if os.environ.get('PYTHONHASHSEED')!='0':cli.error('Run a fresh Python process with PYTHONHASHSEED=0')
    batches=sorted(set(args.batches))
    if not batches or batches[0]!=2 or not set(batches)<={2,4,8,16} or args.repeats<1:cli.error('Expected B2 with optional B4/B8/B16 and at least one repeat')
    if not torch.cuda.is_available():raise RuntimeError('Colab GPU unavailable')
    out=args.out.resolve();adapter=args.adapter_file.resolve()
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(adapter.parent))
    spec=importlib.util.spec_from_file_location('memoir_colab_portable',adapter)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    ctx=module.load(out,model=args.model)
    meta=dict(model=args.model,adapter_identity=ctx.identity,bench_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              adapter_file_sha256=hashlib.sha256(adapter.read_bytes()).hexdigest(),device=device())
    metapath=out/'identity.json'
    if metapath.exists():
        assert json.loads(metapath.read_bytes())==plain(meta),'Model, hardware or source changed'
    else:write(metapath,meta)
    if args.mode=='benchmark':
        benchmark(ctx,out,batches,args.repeats)
    else:
        choice=json.loads((out/'training/comparison.json').read_bytes())
        auth=registration(args.registration_file,out,meta,choice,adapter)
        val=ctx.tours('val_unseen')
        assert len(val)==11 and sum(map(len,val.values()))==33 and len(membership(val))==2349
        dst=out/'val_unseen';dst.mkdir(exist_ok=False)
        b=int(choice['selected_batch'])
        plan=dict(**auth,model=args.model,batch=b,identity_sha256=sha(meta),comparison_sha256=sha(choice),ids_sha256=sha(sorted(membership(val))),
                  n=2349,seed=0,horizon=5,max_pairs=10)
        write(dst/'plan.json',plan)
        result,_=trial(ctx,dst/'run',val,b,'val_unseen','full-val-unseen')
        print('VAL_UNSEEN_RESULT',json.dumps(plain(result['metrics'])),flush=True)

if __name__=='__main__':main()
