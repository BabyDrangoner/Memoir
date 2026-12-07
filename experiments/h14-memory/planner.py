"""Plan on real archived panoramas, acquire unknown panoramas on location, and execute known physical edges."""
from collections import Counter
import math
import networkx as nx
import numpy as np

R=math.pi/6
def angle(h,e):return np.array([math.sin(h),math.cos(h),math.sin(e),math.cos(e)],np.float32)
ANGLE={i:np.stack([angle((k%12-i%12)*R,(k//12-i//12)*R) for k in range(36)]) for i in range(36)}

class ReadBank:
    """Every H14 feature lookup during a forward is restricted to this one previously acquired panorama."""
    def __init__(self,source):
        self.source=source
        self.permitted=None
    def __getitem__(self,key):
        if self.permitted is None:raise RuntimeError('No archived panorama was authorized for a forward')
        expected,value=self.permitted
        if expected!=key:raise RuntimeError('H14 attempted visual access outside its observed panorama')
        return value
    def acquire(self,sim,scan,vp):
        actual=sim.getState()[0]
        if actual.scanId!=scan or actual.location.viewpointId!=vp:raise RuntimeError('Feature read at an unvisited site')
        raw=np.asarray(self.source[scan+'_'+vp][:],dtype=np.float32)
        assert raw.shape[0]==36
        raw.setflags(write=False)
        return raw
    def close(self):self.source.close()

class Pool:
    def __init__(self,scan,owner):
        self.scan=scan;self.owner=owner
        self.photos={};self.graph=nx.DiGraph()
        self.clock=0
    def acquire(self,sim,reader,candidates,iid,t,events):
        state=sim.getState()[0];vp=state.location.viewpointId
        assert state.scanId==self.scan and vp not in self.photos
        view=state.viewIndex;base_y=(view%12)*R;base_e=(view//12-1)*R
        pos=(state.location.x,state.location.y,state.location.z)
        adjacent=[]
        # The 36-direction local sweep in candidates() is restricted to this actual
        # current viewpoint. No call to that sensor is permitted at a virtual site.
        for c in candidates(vp,view):
            y=c.get('normalized_heading',c['heading']+base_y)
            e=c.get('normalized_elevation',c['elevation']+base_e)
            k=c['viewpointId'];p=tuple(c['position']);ang=int(c['pointId'])
            adjacent.append((k,ang,p,float(y),float(e)))
            # Directed edge: its outgoing bearing must itself have been observed at vp.
            self.graph.add_edge(vp,k,weight=math.dist(pos,p),point=ang)
        self.clock+=1
        self.photos[vp]=dict(raw=reader.acquire(sim,self.scan,vp),position=pos,adjacent=adjacent,at=self.clock,origin_iid=iid,origin_step=t)
        events.append(dict(event='physical_panorama',at=vp,stamp=self.clock,real_view=view,position=pos,visible=[[a[0],a[1],a[2]] for a in adjacent]))
    def virtual_ob(self,vp,view,iid,enc):
        p=self.photos[vp];y=(view%12)*R;e=(view//12-1)*R
        cs=[dict(viewpointId=k,pointId=pt,position=xyz,feature=angle(ah-y,ae-e),heading=ah-y,elevation=ae-e) for k,pt,xyz,ah,ae in p['adjacent']]
        return dict(scan=self.scan,instr_id=iid,viewpoint=vp,viewIndex=view,heading=y,elevation=e,position=p['position'],
            candidate=cs,feature=ANGLE[view],instr_encoding=enc)

class Physical:
    def __init__(self,sim,pool,events,counts):
        self.sim=sim;self.pool=pool;self.events=events;self.counts=counts
        self.position=sim.getState()[0].location.viewpointId;self.path=[[self.position]]
    def drive(self,target,t):
        if target==self.position:return
        route=nx.shortest_path(self.pool.graph,self.position,target,weight='weight')
        old=self.position;walked=[];edge_controls=[];meters=0.
        for a,b in zip(route,route[1:]):
            if a!=self.position or a not in self.pool.photos:raise RuntimeError('Attempted motion from an unsensed map node')
            edge=self.pool.graph[a][b]
            state=self.sim.getState()[0];assert state.location.viewpointId==a
            rotations=0
            def index(st):return next((i for i,loc in enumerate(st.navigableLocations) if loc.viewpointId==b),None)
            j=index(state)
            # MatterSim discretizes aiming and provides a local legal-edge sensor.
            # Aim at the bearing recorded at the actually observed source if necessary.
            while j is None:
                view=state.viewIndex;target_view=edge['point'];dh=(target_view%12-view%12)%12
                turn=0 if dh==0 else (1 if dh<=6 else -1)
                pitch=(target_view//12>view//12)-(target_view//12<view//12)
                if not (turn or pitch) or rotations>=8:raise RuntimeError(('Recorded edge could not be executed',a,b,view,target_view))
                self.sim.makeAction([0],[turn],[pitch]);rotations+=1;state=self.sim.getState()[0]
                assert state.location.viewpointId==a
                j=index(state)
            # This is real MatterSim adjacent translation, never teleport/newEpisode.
            self.sim.makeAction([j],[0],[0]);arrived=self.sim.getState()[0]
            assert arrived.location.viewpointId==b
            self.position=b;walked.append(b);meters+=edge['weight']
            edge_controls.append([a,b,j,rotations,edge['weight']]);self.counts['camera_aim_rotations']+=rotations
        self.path.append(walked);self.counts['physical_graph_actions']+=1;self.counts['physical_edges']+=len(walked)
        self.events.append(dict(event='actual_graph_action',decision=t,from_vp=old,to=target,simulated_edges=edge_controls,charged_m=meters))
def run(expert,slot,sim,pool,reader,candidates,iid,tokens,desired=None):
    events=[];counts=Counter();motion=Physical(sim,pool,events,counts)
    init=sim.getState()[0];v=motion.position;view=init.viewIndex
    events.append(dict(event='reset',at=v,view=view,robot_tour=pool.owner,previous_real_panoramas=len(pool.photos),clock=pool.clock))
    virtual_segments=[[v]]
    for t in range(15):
        if v not in pool.photos:
            motion.drive(v,t)
            assert motion.position==v
            pool.acquire(sim,reader,candidates,iid,t,events);counts['real_panorama_acquisitions']+=1
        p=pool.photos[v]
        events.append(dict(event='memory_forward',decision=t,virtual_vp=v,physical_vp=motion.position,source_iid=p['origin_iid'],
            source_step=p['origin_step'],source_stamp=p['at'],current_clock=pool.clock,virtual_heading_view=view))
        counts['queries']+=1;counts['off_location_queries']+=int(v!=motion.position)
        ob=pool.virtual_ob(v,view,iid,tokens)
        g=expert.observe(slot,t,ob);reader.permitted=(pool.scan+'_'+v,p['raw'])
        try:raw=expert.scores(ob,g)
        finally:reader.permitted=None
        if desired is not None:raw=desired(raw,g,v)
        hi=max(raw.values());pr=math.exp(raw[None]-hi)/sum(math.exp(x-hi) for x in raw.values())
        g.node_stop_scores[v]=pr
        winner=max(raw,key=raw.get);terminal=winner is None or len(raw)==1 or t==14
        next_v=max(g.node_stop_scores,key=g.node_stop_scores.get) if terminal else winner
        segment=g.graph.path(v,next_v)
        if segment:virtual_segments.append(segment)
        events.append(dict(event='thought_action',decision=t,terminal=terminal,virtual_target=next_v,virtual_segment=segment))
        if terminal:
            motion.drive(next_v,t);assert motion.position==next_v
            events.append(dict(event='physical_stop',at=motion.position,decision=t));break
        before=segment[-2] if len(segment)>1 else v
        view=pool.graph[before][next_v]['point'];v=next_v
    assert counts['queries']<=15 and counts['physical_graph_actions']<=15 and counts['real_panorama_acquisitions']<=15
    return dict(iid=iid,scan=pool.scan,paths=motion.path,virtual=virtual_segments,counts=dict(counts),events=events)
