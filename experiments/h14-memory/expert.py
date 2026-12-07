"""ScaleVLN's published DUET, using current observations and the instruction-local graph."""
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

import h5py
import numpy as np
import torch
from transformers import BertConfig


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Expert:
    def __init__(self, device, config_path):
        self.device = torch.device(device)
        config = json.loads(Path(config_path).read_bytes())
        root = Path(config_path).resolve().parent
        paths = {k:root / v for k, v in config["paths"].items()}
        for key, expected in config["external_assets"].items():
            asset = root / key
            if digest(asset) != expected:
                raise ValueError(f"ScaleVLN identity mismatch: {asset}")
        self.dimension = config["dimension"]
        pkg = types.ModuleType("scalevln_official_models")
        pkg.__path__ = [str(paths["models"])]
        sys.modules[pkg.__name__] = pkg
        source = importlib.import_module(pkg.__name__ + ".vilmodel")
        self.graph_type = importlib.import_module(pkg.__name__ + ".graph_utils").GraphMap
        cfg = BertConfig.from_json_file(str(paths["bert"]))
        cfg.update(dict(num_l_layers=9, num_pano_layers=2, num_x_layers=4,
            image_feat_size=self.dimension, angle_feat_size=4, obj_feat_size=0,
            obj_loc_size=3, max_action_steps=100, graph_sprels=True, glocal_fuse=True,
            fix_lang_embedding=False, update_lang_bert=True, fix_pano_embedding=False,
            fix_local_branch=False, output_attentions=True, pred_head_dropout_prob=.1,
            use_lang2visn_attn=False))
        self.model = source.GlocalTextPathNavCMT(cfg)
        ck = torch.load(paths["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
        stored = ck["vln_bert"]
        state = stored["state_dict"]
        bare = {k.removeprefix("module.").removeprefix("vln_bert."):v for k,v in state.items()}
        self.model.load_state_dict(bare, strict=True)
        self.model.eval().to(self.device)
        self.identity = dict(external_assets=config["external_assets"], model=config["backbone"],
            feature_dim=self.dimension, model_epoch=int(stored["epoch"]), tensor_count=len(bare),
            upstream_revision=config["upstream_revision"], release_revision=config["release_revision"],
            device_name=torch.cuda.get_device_name(self.device) if self.device.type=="cuda" else str(self.device))
        self.features = h5py.File(paths["features"], "r")
        self.graphs = {}

    @lru_cache(maxsize=80)
    def text(self, tokens):
        ids = torch.tensor([tokens], device=self.device)
        mask = torch.ones_like(ids, dtype=torch.bool)
        return self.model.forward_text(ids, mask), mask

    def observe(self, slot, step, ob):
        if step == 0:
            self.graphs[slot] = self.graph_type(ob["viewpoint"])
        g = self.graphs[slot]
        g.update_graph(ob)
        g.node_step_ids[ob["viewpoint"]] = step+1
        return g

    def close(self):
        self.features.close()
        self.text.cache_clear()

    @torch.inference_mode()
    def scores(self,ob,g):
        vp=ob["viewpoint"]
        cand=ob["candidate"]
        nodes=[v["viewpointId"] for v in cand]
        idx=[int(v["pointId"]) for v in cand]
        other=[j for j in range(36) if j not in set(idx)]
        img=self.features[ob["scan"]+"_"+vp][:].astype(np.float32)
        assert img.shape==(36,self.dimension)
        ids=idx+other
        angles=[v["feature"][-4:] for v in cand]+[ob["feature"][j,-4:] for j in other]
        loc=np.concatenate([np.stack(angles),np.ones((len(ids),3),dtype=np.float32)],axis=1)
        def tensor(x,dtype=torch.float32):
            return torch.as_tensor(np.asarray(x),device=self.device,dtype=dtype).unsqueeze(0)
        n=len(ids)
        nav=tensor([1]*len(idx)+[0]*len(other),torch.long)
        ctx,mask=self.model.forward_panorama_per_step(tensor(img[ids]),None,tensor(loc),nav,torch.tensor([n],device=self.device),None)
        g.update_node_embed(vp,ctx[0].mean(0),rewrite=True)
        for j,node in enumerate(nodes):
            if not g.graph.visited(node):
                g.update_node_embed(node,ctx[0,j])
        if vp!=g.start_vp and g.graph.distance(vp,g.start_vp)>1e4:
            return {}
        # A U08 macro step may leap outside the instruction-local chart. Restrict DUET
        # to its connected observed component; intersection never introduces extra U08 destinations.
        known=[v for v in g.node_positions if g.graph.distance(vp,v)<1e4]
        visited=[v for v in known if g.graph.visited(v)]
        unvisited=[v for v in known if not g.graph.visited(v)]
        keys=[None]+visited+unvisited
        glob=torch.stack([torch.zeros_like(ctx[0,0])]+[g.get_node_embed(v) for v in keys[1:]])[None]
        startpos=g.get_pos_fts(vp,[g.start_vp],ob["heading"],ob["elevation"])
        pos=np.zeros((n+1,14),np.float32);pos[:,:7]=startpos
        if nodes:
            pos[1:len(nodes)+1,7:]=g.get_pos_fts(vp,nodes,ob["heading"],ob["elevation"])
        glob_pos=g.get_pos_fts(vp,keys,ob['heading'],ob['elevation'])
        rel=np.zeros((len(keys),len(keys)),np.float32)
        for i in range(1,len(keys)):
            for j in range(1,i):
                rel[i,j]=rel[j,i]=g.graph.distance(keys[i],keys[j])
        txt,m=self.text(tuple(int(v) for v in ob["instr_encoding"][:200]))
        # All per-slot arrays are unpadded. Candidate embeddings of unvisited nodes
        # are bearings projected from a previously observed panorama.
        navout=self.model.forward_navigation_per_step(txt,m,glob,
                tensor([g.node_step_ids.get(v,0) for v in keys],torch.long),tensor(glob_pos),
                tensor([True]*len(keys),torch.bool),tensor(rel),tensor([False]+[True]*len(visited)+[False]*len(unvisited),torch.bool),
                [keys],torch.cat([torch.zeros_like(ctx[:,:1]),ctx],1),tensor(pos),tensor([True]*(n+1),torch.bool),
                tensor([True]*(len(idx)+1)+[False]*len(other),torch.bool),None,[[None]+nodes])
        values=navout['fused_logits'][0].detach().cpu().tolist()
        scores={v:float(val) for v,val in zip(keys,values) if v is None or v in unvisited}
        assert all(np.isfinite(val) for val in scores.values())
        return scores
