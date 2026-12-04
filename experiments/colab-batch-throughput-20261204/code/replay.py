"""Record and evaluate an independent reproduction of the published batch experiment."""
import argparse
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import batch_eval as bench

HERE = Path(__file__).resolve().parent
KIT = HERE / "kit"
sys.path.insert(0, str(KIT))
import portable


def read(path):
    return json.loads(path.read_bytes())


def protocol(out):
    identity = read(out / "identity.json")
    comparison = read(out / "training/comparison.json")
    roster = read(out / "training/roster.json")
    selected = comparison["selected_batch"]
    if (identity["model"] != "author" or comparison["seed"] != 0 or comparison["repeats"] != 2
            or comparison["batches"] != [2, 4, 8] or comparison["n"] != 76):
        raise ValueError("Expected the author checkpoint and the published training benchmark.")
    if (len(bench.membership(roster)) != 76 or selected not in (4, 8)
            or str(selected) not in comparison["per_batch"]):
        raise ValueError("Missing the 76-instruction roster or a completed larger batch.")
    if (identity["bench_sha256"] != bench.file_sha(HERE / "batch_eval.py")
            or identity["adapter_file_sha256"] != bench.file_sha(KIT / "portable.py")
            or identity["adapter_identity"]["checkpoint_sha256"] != portable.AUTHOR):
        raise ValueError("Changed source files or author checkpoint.")
    return {
        "model": "author", "split": "val_unseen", "n": 2349, "seed": 0, "horizon": 5,
        "max_pairs": 10, "batch": selected, "device_uuid": identity["device"]["uuid"],
        "checkpoint_sha256": portable.AUTHOR, "replay_sha256": bench.file_sha(HERE / "replay.py"),
        "identity_sha256": bench.file_sha(out / "identity.json"),
        "comparison_sha256": bench.file_sha(out / "training/comparison.json"),
        "roster_sha256": bench.file_sha(out / "training/roster.json"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["record", "evaluate"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    receipt_path = out / "reproduction-receipt.json"
    current = protocol(out)
    if args.action == "record":
        if (out / "val_unseen").exists():
            raise FileExistsError("This output already contains a validation attempt.")
        receipt = {
            "scope": "independent-reproduction", "run_id": str(uuid.uuid4()),
            "recorded_utc": datetime.now(timezone.utc).isoformat(), "protocol": current,
        }
        with receipt_path.open("x", encoding="utf-8") as fp:
            json.dump(receipt, fp, indent=2)
            fp.write("\n")
        print(receipt_path)
        return

    receipt = read(receipt_path)
    if receipt["scope"] != "independent-reproduction" or receipt["protocol"] != current:
        raise ValueError("The recorded benchmark or evaluation inputs changed.")
    if not __debug__ or os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Use Python assertions and start Python with PYTHONHASHSEED=0.")
    ctx = portable.load(out, model="author")
    identity = read(out / "identity.json")
    if identity["adapter_identity"] != ctx.identity or identity["device"] != bench.device():
        raise RuntimeError("Weights, hardware, runtime or source changed since the benchmark.")
    validation = out / "val_unseen"
    validation.mkdir()
    tours = ctx.tours("val_unseen")
    ids = bench.membership(tours)
    if len(ids) != 2349 or len(tours) != 11 or sum(map(len, tours.values())) != 33:
        raise ValueError("Unexpected val_unseen membership.")
    plan = dict(current, run_id=receipt["run_id"], receipt_sha256=bench.file_sha(receipt_path),
                ids_sha256=bench.sha(sorted(ids)))
    bench.write(validation / "plan.json", plan)
    result, _ = bench.trial(ctx, validation / "run", tours, current["batch"], "val_unseen", "full-val-unseen")
    print("VAL_UNSEEN_RESULT", json.dumps(result["metrics"]), flush=True)


if __name__ == "__main__":
    main()
