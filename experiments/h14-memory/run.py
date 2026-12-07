"""Run the frozen single-H14 IR2R policy using a Memoir checkout and external assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source.resolve(strict=True))


def verify_sources(repo, arm):
    runs = json.loads((HERE / "release.json").read_bytes())["runs"]
    release = runs["memory" if arm == "native" else arm]
    files = {
        "iter_env.py": repo / "nav_src/envs/r2r/iter_env.py",
        "data_utils.py": repo / "nav_src/envs/r2r/data_utils.py",
        "utils/data.py": repo / "utils/data.py",
    }
    expected = {**release["code_files"],
                "config-h14-alone.json": release["config"]["native_config_sha256"]}
    for name, digest in expected.items():
        path = files.get(name, HERE / name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen source differs: {path}")


def launch(args, lab):
    model = lab / "scalevln"
    model.mkdir()
    # Expert resolves the config file before locating all adjacent assets.
    shutil.copyfile(HERE / "config-h14-alone.json", model / "config-h14-alone.json")
    for name in ("bert-config.json", "expert.py", "online.py"):
        link(HERE / name, model / name)
    link(HERE / "planner.py", model / "remembered-planning/planner.py")
    link(args.memoir_root, lab / "gate-training/kit/Memoir")
    link(HERE / "panels/discovery.json", lab / "menu-eval-v2/discovery/native/identity.json")
    link(HERE / "panels/confirm.json", lab / "duet-confirm/native/identity.json")
    paths = json.loads((model / "config-h14-alone.json").read_bytes())["paths"]
    cmd = [sys.executable, "-P", "-u", str(HERE / "evaluate.py"),
           "--panel", args.panel, "--arm", args.arm, "--output", str(args.output)]
    if args.identity_only:
        cmd.append("--identity-only")
    else:
        for source, key in ((args.models, "models"), (args.weights, "checkpoint"),
                            (args.features, "features")):
            link(source, model / paths[key])
    if args.head:
        if not args.head.is_file():
            raise FileNotFoundError(args.head)
        cmd.extend(["--head", str(args.head)])
    if args.receipt:
        cmd.extend(["--receipt", str(args.receipt)])
    env = dict(os.environ, H14_LAB=str(lab), MEMOIR_DATASETS=str(args.datasets or lab),
               PYTHONHASHSEED="0", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1")
    return subprocess.run(cmd, env=env).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memoir-root", type=Path, default=HERE.parents[1])
    parser.add_argument("--datasets", type=Path, help="dataset directory containing R2R/")
    parser.add_argument("--models", type=Path, help="ScaleVLN VLN-DUET/map_nav_src/models directory")
    parser.add_argument("--weights", type=Path, help="released duet_vit-h14_ft_best_val_unseen")
    parser.add_argument("--features", type=Path, help="released clip_vit-h14_mp3d_original.hdf5")
    parser.add_argument("--panel", choices=("discovery", "confirm", "val_unseen"), default="discovery")
    parser.add_argument("--arm", choices=("memory", "head", "both", "native"), default="memory")
    parser.add_argument("--head", type=Path, help="value head checkpoint for head/both")
    parser.add_argument("--output", required=True, type=Path, help="new run directory")
    parser.add_argument("--receipt", type=Path, help="registered access for a full val_unseen run")
    parser.add_argument("--identity-only", action="store_true", help="print model identity and exit")
    args = parser.parse_args()
    if not __debug__:
        parser.error("the frozen evaluator requires enabled assertions")
    if bool(args.head) != (args.arm in ("head", "both")):
        parser.error("--head is required exactly for head and both")
    if not args.identity_only:
        if not all((args.datasets, args.models, args.weights, args.features)):
            parser.error("evaluation requires --datasets, --models, --weights and --features")
        if args.panel == "val_unseen" and not args.receipt:
            parser.error("val_unseen requires --receipt")
    verify_sources(args.memoir_root, args.arm)
    with tempfile.TemporaryDirectory(prefix="memoir-h14-") as tmp:
        return launch(args, Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
