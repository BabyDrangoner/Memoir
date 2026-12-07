"""Run the released ScaleVLN policy in the frozen IR2R environment/scorer."""
from collections import Counter
import gzip
import importlib.util
import json
import math
from pathlib import Path
import torch

spec = importlib.util.spec_from_file_location("released_scalevln", Path(__file__).with_name("expert.py"))
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)
PUBLIC_KEYS = ("scan", "instr_id", "viewpoint", "position", "heading", "elevation", "viewIndex", "feature", "candidate", "instr_encoding")


def observation(ob):
    return {k:ob[k] for k in PUBLIC_KEYS}


class Policy:
    def __init__(self, config, out):
        self.expert = source.Expert("cuda", config)
        self.log = gzip.open(out/"scale-decisions.jsonl.gz", "xt")
        (out/"scale-identity.json").write_text(json.dumps(self.expert.identity, indent=2))
        self.counts = Counter()

    def close(self):
        self.log.close()
        self.expert.close()

    @torch.inference_mode()
    def rollout(self, primary, extended_memory=True):
        env = primary.env
        raw, _ = env.reset()
        slots = [(i,j) for i,batch in enumerate(raw) for j,ob in enumerate(batch) if ob is not None]
        # These label fields are passed through for the common scorer, outside policy inputs.
        rows = []
        for i,j in slots:
            ob = raw[i][j]
            row = dict(instr_id=ob["instr_id"], scan=ob["scan"], cluster_id=i, robot_id=j,
                gt_path=ob["gt_path"], gt_length=ob["distance"], path=[[ob["viewpoint"]]], details={})
            for k in ("imagined_obs","obs_labels","obs_soft_labels","imagined_actions","action_labels"):
                row[k] = [[] for _ in range(5)]
            rows.append(row)
        done = set()
        bearings = {slot:{} for slot in slots}
        for step in range(15):
            for row, slot in zip(rows, slots):
                if slot in done:
                    continue
                i,j = slot
                ob = observation(raw[i][j])
                here = ob["viewpoint"]
                g = self.expert.observe(slot, step, ob)
                scores = self.expert.scores(ob, g)
                assert None in scores
                for c in ob["candidate"]:
                    bearings[slot][here,c["viewpointId"]] = int(c["pointId"])
                max_score = max(scores.values())
                stop_p = math.exp(scores[None]-max_score)/sum(math.exp(v-max_score) for v in scores.values())
                g.node_stop_scores[here] = stop_p
                action = max(scores,key=scores.get)
                terminal = action is None or len(scores)==1 or step == 14
                target = max(g.node_stop_scores,key=g.node_stop_scores.get) if terminal else action
                self.log.write(json.dumps([ob["scan"],ob["instr_id"],step,here,ob["heading"],action,
                    target,terminal,[[k,v] for k,v in scores.items()]],allow_nan=False)+"\n")
                self.counts["decisions"] += 1
                if target != here:
                    segment = g.graph.path(here,target)
                    assert segment and segment[-1] == target
                    row["path"].append(segment)
                    if not terminal:
                        before = segment[-2] if len(segment)>1 else here
                        view = bearings[slot][before,target]
                        env.env.sims[i][j].newEpisode([ob["scan"]],[target],
                            [(view%12)*math.radians(30)],[(view//12-1)*math.radians(30)])
                if terminal:
                    self.counts["retrospective_return"] += int(target != here)
                    done.add(slot)
            if len(done) == len(slots):
                break
            raw = env._get_obs(t=step)
        assert len(done)==len(slots)
        # Standard IR2R observer is isolated from the instruction-local expert.
        if extended_memory:
            env.check_reach()
        return rows


def install(model, agents, adapter, settings, out):
    cfg = json.loads(settings.read_bytes())
    assert cfg["mode"] == "alone"
    policy = Policy(settings, out)
    def bind(primary, shadow, adjust_primary, n=2):
        primary.rollout = lambda **kwargs: policy.rollout(primary, **kwargs)
        return policy.counts
    model.mc.install = bind
    return policy
