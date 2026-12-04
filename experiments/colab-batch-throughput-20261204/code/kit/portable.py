"""Portable frozen Memoir navigation loader. All benchmark/evaluation traversal is external."""
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap
import types

KIT = Path(__file__).resolve().parent
SOURCE = KIT / "Memoir"
R2R = KIT / "datasets/R2R"
WEIGHTS = KIT / "weights"
POLICY = KIT / "policy"
FEATURE = "features/clip_vit-b16_mp3d_hm3d_gibson.hdf5"
AUTHOR = "8c91d263e806ca0e478fdb13d0a8489576fd3d4bd82d313de277e87c6dcb109d"
LOOP = "1d61693c0732db6b09f4223f1b426f128edde8b74bd99aa5f2393de93a039de6"
E8 = "55ecffba35d4cb3807037494d11b57ca13c171f4514f225fdc1d88c21ca0443d"
U03 = "c8a1ad600fbdd39821c900d57b584e6f80af6a2833d508f9a82758f162a89a19"
U03_DONOR = "0ff58edfc78023b68f7ebb785113d987d2ea1e1ff4a99ab920eeb5d33b0a8658"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class Context:
    def __init__(self, out, model):
        require(model in ("author", "u03"), "Select author or u03 explicitly")
        out = Path(out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        sys.path[:0] = list(map(str, (POLICY, SOURCE, SOURCE/"scripts")))
        os.chdir(SOURCE)
        import torch
        import dual
        import teacher_guard
        from compose import json_sha, tensor_records
        from drama_ir2r import author_args, configure_numerics, NUMERICS
        from loop_pretrain_evaluate import normalized_author
        from nav_src.iter_nav.agent_ir2r import GMapNavAgent
        from stop_module import load_adapter

        frozen = read(KIT/"source-identity.json")
        self.frozen = frozen
        self.feature_subset = read(KIT/"feature-subset.json")
        self.model = model
        source_manifest = read(KIT/"code-files.json")
        for name, expected in source_manifest.items():
            require(sha(KIT/name) == expected, "Changed portable source: "+name)
        feature_sha = sha(R2R/FEATURE)
        require(feature_sha in (self.feature_subset["sha256"], frozen["assets"][FEATURE]), "Unknown feature file")
        require(sha(WEIGHTS/"author.pt") == AUTHOR, "Author checkpoint SHA256 mismatch")
        require(sha(R2R/"tours_iVLN.json") == frozen["assets"]["tours_iVLN.json"], "Tour file SHA mismatch")
        configure_numerics({"numerics":NUMERICS})
        self.seed(0)
        self.cfg = author_args(dict(datasets=str(R2R.parent),run_dir=str(out),batch_size=2,seed=0), frozen["architecture"])
        self.cfg.drama_loop_iterations, self.cfg.max_pairs, self.cfg.look_ahead_steps = 2, 10, 5
        self.cfg_author = copy.copy(self.cfg)
        self.cfg_author.world_model_backend = "tssm"
        self.cfg_author.initialize_drama_world = False
        self.cfg_author.drama_loop_iterations = None
        self.loop = self.adapter = None
        donors = {"author_tssm_checkpoint_file_sha256":AUTHOR}
        if model == "u03":
            path = WEIGHTS/"loop6004.raw.pt"
            require(path.is_file(), "U03 requires verified weights/loop6004.raw.pt (bare complete composed state_dict)")
            require(sha(WEIGHTS/"e8.pt") == E8, "E8 SHA mismatch")
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            require(json_sha(tensor_records(state)) == LOOP, "Loop 6004 tensor state differs")
            self.loop = GMapNavAgent(self.cfg, None, 0)
            self.loop.vln_bert.vln_bert.load_state_dict(state, strict=True)
            del state
            self.adapter = load_adapter(WEIGHTS/"e8.pt","cuda",expected_base_sha256=LOOP)
            donors.update(loop6004_retained_checkpoint_file_sha256=U03_DONOR,
                          loop6004_composed_tensor_sha256=LOOP, loop_e8_stop_file_sha256=E8)
            require(json_sha(donors) == U03, "U03 source identity mismatch")
        self.author = GMapNavAgent(self.cfg_author, None, 0)
        state = normalized_author(torch.load(WEIGHTS/"author.pt",map_location="cpu",mmap=True,weights_only=True))
        self.author.vln_bert.vln_bert.load_state_dict(state,strict=True)
        del state
        self.diagnostics = []
        if not getattr(GMapNavAgent, "_portable_teacher_guard", False):
            teacher_guard.install_teacher_guard(GMapNavAgent, lambda event: None)
            GMapNavAgent._portable_teacher_guard = True
        for agent in [x for x in (self.loop, self.author) if x is not None]:
            agent.feedback = "argmax"
            agent.vln_bert.requires_grad_(False).eval()
        if model == "u03" and not getattr(dual, "_portable_teacher_path", False):
            native_generator = dual.generator_source
            dual.generator_source = lambda original: teacher_guard.protect_generated_source(native_generator(original))
            dual._portable_teacher_path = True
        if model == "author":
            original = GMapNavAgent.rollout
            source = teacher_guard.protect_generated_source(textwrap.dedent(inspect.getsource(original)))
            namespace = dict(original.__globals__)
            exec(compile(source, "<optional_teacher_path_guard>", "exec"),namespace)
            self.native_author_rollout = types.MethodType(namespace["rollout"],self.author)
        self.identity = dict(model=model, checkpoint_sha256=U03 if self.loop else AUTHOR,
                donors=donors, feature_sha256=feature_sha, source_commit=frozen["source_commit"],
                source_manifest_sha256=sha(KIT/"code-files.json"), tours_sha256=frozen["assets"]["tours_iVLN.json"],
                horizon=5,max_pairs=10,feedback="argmax",numerics=NUMERICS,
                dataset_revision="4fb5ed6685645065b5cf637b6b2239183471c856")
        self.verified_assets = set()

    def tours(self, split):
        require(split in ("train","val_unseen"), "Unsupported split")
        return read(R2R/"tours_iVLN.json")[split]

    @staticmethod
    def seed(seed):
        from drama_pretrain import seed_all
        seed_all(seed)

    def environment(self, split, tours, batch_size):
        from nav_src.envs.r2r.data_utils import construct_instrs
        from nav_src.envs.r2r.iter_env import IR2RNavBatch
        from utils.data import ImageFeaturesDB
        require(split in ("train","val_unseen"),"Unsupported navigation split")
        if self.identity["feature_sha256"] == self.feature_subset["sha256"]:
            require(set(tours) <= set(self.feature_subset["sizes"]), "Requested a scan outside the feature subset")
        names = [f"annotations/R2R_{split}_enc.json"] + [f"connectivity/{s}_connectivity.json" for s in tours]
        for name in names:
            if name not in self.verified_assets:
                require(sha(R2R/name) == self.frozen["assets"][name], "Asset SHA mismatch: "+name)
                self.verified_assets.add(name)
        ids = {i for ts in tours.values() for t in ts for i in t}
        rows = [r for r in construct_instrs(self.cfg.anno_dir,"r2r",[split],"bert",self.cfg.max_instr_len) if r["instr_id"] in ids]
        require(len(rows)==len(ids),"Requested IDs missing from annotations")
        return IR2RNavBatch(ImageFeaturesDB(self.cfg.img_ft_file,self.cfg.image_feat_size),rows,
                   self.cfg.connectivity_dir,copy.deepcopy(tours),num_robots=1,batch_size=batch_size,
                   angle_feat_size=self.cfg.angle_feat_size,seed=0,name=split)

    def install(self, env, out):
        from stop_nav import Decisions
        from dual import install
        for agent in [x for x in (self.loop,self.author) if x is not None]:
            agent.env = env
            agent.args.batch_size = env.batch_size
            agent.__dict__.pop("rollout",None)
            agent.store_obs.clear()
            agent.scanvp_cands.clear()
            agent.results, agent.full_results, agent.gmaps = {}, [], []
            agent.logs.clear()
            agent.feedback = "argmax"
            agent.loss, agent.losses = 0, []
        if self.loop is None:
            self.author.rollout = self.native_author_rollout
            return self.author
        decision = Decisions(Path(out), self.adapter)
        install(self.loop,self.author,decision.adjust)
        return self.loop


def load(out, *, model):
    return Context(out,model)
