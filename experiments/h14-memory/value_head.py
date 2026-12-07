"""Frozen-H14 candidate features and a two-outcome value head for decision forks."""
from collections import Counter
import math
import numpy as np
import torch
from torch import nn

# Orthonormal random projections are fixed, not estimated on scene observations.
WIDTH = 32
GEN = np.random.default_rng(80607)
PROJECTION = np.linalg.qr(GEN.normal(size=(768, WIDTH)))[0].astype('float32')
BASE_DIM = 10 + 4 * WIDTH
MEMORY_DIM = 4
INPUT_DIM = BASE_DIM + MEMORY_DIM


def candidate_features(expert, raw, g, v, tokens):
    nodes = list(raw)
    assert None in raw
    vis = torch.stack([g.get_node_embed(v if a is None else a) for a in nodes]).detach().float().cpu().numpy()
    txt, mask = expert.text(tuple(map(int, tokens[:200])))
    # Single current instruction only; do not include special tokens when possible.
    used = txt[0, 1:-1] if txt.shape[1] > 2 else txt[0]
    language = used.mean(0).detach().float().cpu().numpy()
    def projected(array):
        normalized = array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-8)
        return (normalized @ PROJECTION) * math.sqrt(768)
    p = projected(vis)
    text = projected(language)
    current = p[nodes.index(None)]
    scores = np.array([raw[k] for k in nodes])
    top = float(scores.max())
    step = int(g.node_step_ids[v]) - 1
    visited = len(g.node_step_ids)
    scalars = []
    for j, a in enumerate(nodes):
        angle = np.zeros(3)
        if a is not None:
            offset = np.array(g.node_positions[a]) - g.node_positions[v]
            angle = offset / max(1e-6, np.linalg.norm(offset))
        walk = 0. if a is None else g.graph.distance(v, a)
        hops = 0 if a is None else len(g.graph.path(v, a))
        scalars.append([a is None, max(-5., (scores[j]-top)/4.), max(-5., min(5., (scores[j]-raw[None])/4.)),
                        math.log1p(walk)/2, min(10,hops)/5., step/14., min(15,visited)/15.,
                        min(30,len(nodes))/15., angle[2], float(hops == 1)])
    x = np.concatenate([np.asarray(scalars), p, p-current, np.broadcast_to(text, p.shape), p*text], axis=1)
    assert x.shape == (len(nodes), BASE_DIM) and np.isfinite(x).all()
    return nodes, x.astype('float32')


def memory_features(nodes, v, pool, physical_vp):
    """Availability and paid travel on the agent's observed directed graph."""
    context = np.zeros((len(nodes), MEMORY_DIM), dtype=np.float32)
    if pool is None or physical_vp is None:
        return context
    import networkx as nx
    costs = nx.single_source_dijkstra_path_length(pool.graph, physical_vp, weight="weight") if physical_vp in pool.graph else {physical_vp:0.}
    for i,node in enumerate(nodes):
        dest = v if node is None else node
        distance = costs.get(dest)
        context[i] = [1., dest in pool.photos, math.log1p(distance)/2. if distance is not None else 0.,
                      distance is not None]
    return context


class ForkHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(INPUT_DIM,32), nn.LayerNorm(32), nn.GELU(),
                                     nn.Dropout(.12), nn.Linear(32,16), nn.GELU())
        self.outputs = nn.Linear(16,2)

    def forward(self,x):
        return self.outputs(self.encoder(x))


class ValueController:
    def __init__(self, checkpoint, strength=1.0):
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.model = ForkHead()
        self.model.load_state_dict(state['model'], strict=True)
        self.model.eval()
        self.gain = float(state['gain']) * float(strength)
        self.counts = Counter()

    @torch.inference_mode()
    def rescore(self, expert, raw, g, v, tokens, pool=None, physical_vp=None):
        self.counts['decisions'] += 1
        if len(raw) < 3 or max(raw, key=raw.get) is None:
            return raw
        top = max(raw.values())
        contenders = [a for a in raw if a is not None and raw[a] >= top-3.]
        if len(contenders) < 2:
            return raw
        self.counts['eligible_forks'] += 1
        nodes,x = candidate_features(expert, raw, g, v, tokens)
        x = np.concatenate([x, memory_features(nodes, v, pool, physical_vp)], axis=1)
        values = self.model(torch.from_numpy(x)).sigmoid().prod(-1).tolist()
        predicted = dict(zip(nodes, values))
        native = max(contenders,key=raw.get)
        best = max(contenders,key=lambda a: raw[a] + self.gain*predicted[a])
        if best == native:
            return raw
        # Preserve the relative STOP logit and the normalizer exactly; only exchange MOVE destinations.
        corrected = dict(raw)
        corrected[best],corrected[native] = raw[native],raw[best]
        if max(corrected,key=corrected.get) != best:
            corrected = {best:corrected[best], **corrected}
        self.counts['changed_move'] += 1
        return corrected
