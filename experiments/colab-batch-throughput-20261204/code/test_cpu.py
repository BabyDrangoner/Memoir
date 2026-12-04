"""CPU-only contract check for counting, ordered tours, pairings and route audit."""
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import networkx as nx
import time

import batch_eval as bench

class Timer:
    def __init__(self,**k): pass
    def record(self):self.at=time.perf_counter()
    def synchronize(self):pass
    def elapsed_time(self,other):return 1000*(other.at-self.at)


class Agent:
    def __init__(self,env,ids):
        self.env=env;self.ids=ids
    def rollout(self):return self.next_rows
    def test(self,**kwargs):
        self.results={}
        for ids in (self.ids[:2],self.ids[2:],self.ids[:2]):
            self.next_rows=[dict(instr_id=i,scan='scene',gt_path=['a','b'],gt_length=2,trajectory=[['a'],['b']]) for i in ids]
            for row in self.rollout():self.results.setdefault(row['instr_id'],row)
    def get_results(self):return list(self.results.values())

class Context:
    def environment(self,split,tours,batch):
        ids=sorted(bench.membership(tours));g=nx.Graph();g.add_edge('a','b',weight=2)
        e=SimpleNamespace(batch_size=batch,num_robots=1,gt_trajs={i:('scene',['a','b']) for i in ids},graphs={'scene':g},
            shortest_distances={'scene':dict(nx.all_pairs_dijkstra_path_length(g,weight='weight'))})
        def evaluate(pred):
            raw=[dict.fromkeys(bench.ROWS,0) for i in ids]
            for i,r in zip(ids,raw):r.update(instr_id=i,scan='scene',oracle_success=1,success=1,spl=1.,trajectory_lengths=2)
            return {'sr':100.,'spl':100.},{k:[r[k] for r in raw] for k in bench.ROWS}
        e.eval_metrics=evaluate
        return e
    def install(self,env,out):
        return Agent(env,sorted(env.gt_trajs))

def main():
    data=Path(__file__).resolve().parent/'kit/datasets/R2R/tours_iVLN.json'
    tours=json.loads(data.read_bytes())
    assert len(bench.membership(bench.roster(tours['train'],[2,4,8])))==76
    assert len(bench.membership(bench.roster(tours['train'],[2,4,8,16])))==152
    assert len(bench.membership(tours['val_unseen']))==2349
    cuda=SimpleNamespace(synchronize=lambda:None,empty_cache=lambda:None,reset_peak_memory_stats=lambda:None,
          memory_allocated=lambda:0,max_memory_allocated=lambda:0,max_memory_reserved=lambda:0,Event=Timer)
    with TemporaryDirectory() as temp,patch.object(bench.torch,'cuda',cuda),patch.object(bench,'seeds',lambda n:None):
        result,trace=bench.trial(Context(),Path(temp)/'run',{'s':[['1','2'],['3']]},2,'train','synthetic')
        assert result['n']==result['audit_instructions']==3
        assert result['first_coverage']['returned']==3 and result['first_coverage']['padded_slots']==1
        assert result['full_native']['returned']==5 and result['full_native']['duplicates']==2
        assert bench.paired(trace,trace)==dict(changed_trajectories=0,changed_endpoints=0,rescued=0,harmed=0)
    print('PASS CPU training-roster selection, duplicate/padding accounting, paired outcomes and route audit.')

if __name__=='__main__':main()
