"""Rescore one complete IR2R split from archived H14 trajectories on CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nav_src.envs.eval_utils import cal_dtw, compute_tour_ndtw


def scan_distances(connectivity_file):
    nodes = json.loads(connectivity_file.read_bytes())
    graph = nx.Graph()
    for i, node in enumerate(nodes):
        if not node["included"]:
            continue
        graph.add_node(node["image_id"])
        for j, connected in enumerate(node["unobstructed"]):
            other = nodes[j]
            if not connected or not other["included"]:
                continue
            if not other["unobstructed"][i]:
                raise ValueError(f"Asymmetric edge in {connectivity_file}: {i}, {j}")
            if i < j:
                length = math.dist(node["pose"][3:12:4], other["pose"][3:12:4])
                graph.add_edge(node["image_id"], other["image_id"], weight=length)

    # dtw-python passes numeric coordinates to its distance callback.
    ids = {viewpoint: i for i, viewpoint in enumerate(graph)}
    distances = np.full((len(ids), len(ids)), np.inf)
    for source, row in nx.all_pairs_dijkstra_path_length(graph):
        for target, distance in row.items():
            distances[ids[source], ids[target]] = distance
    return ids, distances


def tour_positions(viewpoints, episode):
    return [{"episode_id": episode, "position": vp} for vp in viewpoints]


def rescore(predictions_file, r2r, split):
    payload = predictions_file.read_bytes()
    rows = json.loads(payload)
    predictions = {row["instr_id"]: row for row in rows}
    scans = json.loads((r2r / "tours_iVLN.json").read_bytes())[split]
    roster = [iid for tours in scans.values() for tour in tours for iid in tour]
    if (not roster or len(set(roster)) != len(roster) or len(predictions) != len(rows)
            or predictions.keys() != set(roster)):
        raise ValueError("Expected exactly one prediction and one tour slot per instruction")

    annotations = json.loads((r2r / "annotations" / f"R2R_{split}_enc.json").read_bytes())
    references = {f'{row["path_id"]}_{i}': (row["scan"], row["path"])
                  for row in annotations for i in range(len(row["instructions"]))}
    episode_scores, head_scores, full_scores = [], [], []
    segment_count = viewpoint_count = different_stop_count = 0
    for scan, tours in scans.items():
        ids, distances = scan_distances(r2r / "connectivity" / f"{scan}_connectivity.json")

        def distance(x, y):
            return distances[int(x[0]), int(y[0])]

        for tour in tours:
            heads, full, gold = [], [], []
            for episode, iid in enumerate(tour):
                record = predictions[iid]
                scene, reference = references[iid]
                if scene != scan or record["scan"] != scan or record["gt_path"] != reference:
                    raise ValueError(f"Scene or ground-truth path mismatch for {iid}")
                segments = record["trajectory"]
                if not segments or any(not isinstance(s, list) or not s for s in segments):
                    raise ValueError(f"Empty or malformed action segment for {iid}")
                if segments[0][0] != reference[0]:
                    raise ValueError(f"Start viewpoint mismatch for {iid}")
                physical = [ids[vp] for segment in segments for vp in segment]
                target = [ids[vp] for vp in reference]
                episode_scores.append(cal_dtw(distances, physical, target)["nDTW"])
                heads.extend(tour_positions([ids[s[0]] for s in segments], episode))
                full.extend(tour_positions(physical, episode))
                gold.extend(tour_positions(target, episode))
                segment_count += len(segments)
                viewpoint_count += len(physical)
                different_stop_count += segments[-1][0] != segments[-1][-1]
            head_scores.append(len(tour) * compute_tour_ndtw(heads, gold, distance))
            full_scores.append(len(tour) * compute_tour_ndtw(full, gold, distance))

    n = len(rows)
    return {
        "split": split,
        "instructions": n,
        "tours": len(head_scores),
        "predictions_sha256": hashlib.sha256(payload).hexdigest(),
        "episode_nDTW": 100 * math.fsum(episode_scores) / n,
        "author_t_ndtw": 100 * math.fsum(head_scores) / n,
        "regrouping_each_viewpoint_as_a_segment": 100 * math.fsum(full_scores) / n,
        "mean_segment_heads": segment_count / n,
        "mean_physical_viewpoints": viewpoint_count / n,
        "final_segment_head_differs_from_stop": different_stop_count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--r2r", type=Path, required=True,
                        help="R2R directory containing tours_iVLN.json, annotations/ and connectivity/")
    parser.add_argument("--split", choices=("val_seen", "val_unseen"), required=True)
    args = parser.parse_args()
    print(json.dumps(rescore(args.predictions, args.r2r, args.split), indent=2, allow_nan=False))
