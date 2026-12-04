"""Download and SHA-verify the exact public navigation inputs into this code directory."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

KIT = Path(__file__).resolve().parent / "kit"
sys.path.insert(0, str(KIT / "Memoir/scripts"))
from colab_full_assets import stage_file

manifest = json.loads((KIT / "Memoir/configs/colab-full-assets.json").read_bytes())
revision = "4fb5ed6685645065b5cf637b6b2239183471c856"
if manifest["repository"] != "xyz9911/Memoir" or manifest["revision"] != revision:
    raise RuntimeError("Unexpected dataset revision")
base = f"https://huggingface.co/datasets/xyz9911/Memoir/resolve/{revision}"
inputs = {"annotations/R2R_train_enc.json", "annotations/R2R_val_unseen_enc.json", "tours_iVLN.json",
          "features/clip_vit-b16_mp3d_hm3d_gibson.hdf5"}
inputs.update(name for name in manifest["files"] if name.startswith("connectivity/"))

def fetch(name):
    stage_file(KIT / "datasets/R2R", base, name, manifest["files"][name], False)

if __name__ == "__main__":
    checkpoint = {"bytes": 1089484253, "sha256": "8c91d263e806ca0e478fdb13d0a8489576fd3d4bd82d313de277e87c6dcb109d"}
    weights = KIT / "weights"
    weights.mkdir(exist_ok=True)
    # The downloader verifies length and SHA before committing the partial file.
    stage_file(weights, base + "/outputs/ir2r_result/ckpts", "best_val_unseen", checkpoint, False)
    author = weights / "author.pt"
    if author.exists() or author.is_symlink():
        if not author.is_symlink() or author.readlink() != Path("best_val_unseen"):
            raise FileExistsError(f"Different local checkpoint already at {author}")
    else:
        author.symlink_to("best_val_unseen")
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, sorted(inputs, key=lambda n: -manifest["files"][n]["bytes"])))
    print(f"Verified the author weights and {len(inputs)} data files.")
