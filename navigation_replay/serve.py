"""Serve the navigation replay and optional read-only Memoir archives on localhost."""

import argparse
import json
import math
import mimetypes
import os
import re
import shutil
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


APP = Path(__file__).resolve().parent
SPLITS = ("val_seen", "val_unseen")


def existing_file(directory, name):
    """Keep validated relative paths and their resolved symlinks inside the configured root."""
    if directory is None:
        raise FileNotFoundError(name)
    path = (directory / name).resolve()
    if directory.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError(name)
    return path


def first_existing(directory, names):
    for name in names:
        try:
            return existing_file(directory, name)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(names[0])


def annotation_lookup(path):
    with path.open(encoding="utf-8") as source:
        rows = json.load(source)
    instructions = {}
    for row in rows:
        path_nodes = row.get("path")
        scan = row.get("scan")
        has_start = (isinstance(path_nodes, list) and path_nodes
                     and isinstance(path_nodes[0], str) and path_nodes[0].strip()
                     and isinstance(scan, str) and scan.strip())
        valid_path = (has_start and len(path_nodes) > 1
                      and all(isinstance(node, str) and node.strip() for node in path_nodes))
        for index, instruction in enumerate(row["instructions"]):
            if not isinstance(instruction, str):
                raise ValueError("Invalid R2R instruction")
            entry = {"instruction": instruction}
            if has_start:
                entry.update(scan=scan, viewpoint=path_nodes[0])
                if isinstance(row.get("heading"), (int, float)) and math.isfinite(row["heading"]):
                    entry["heading"] = row["heading"]
            if valid_path:
                entry["path"] = path_nodes
            instructions[f"{row['path_id']}_{index}"] = entry
    return instructions


class Archive:
    def __init__(self, predictions=None, connectivity=None, annotations=None,
                 scans=None, candidate_views=None, views=None, floorplans=None):
        self.floorplans = floorplans
        self.predictions = predictions
        self.connectivity = connectivity
        self.annotations = annotations
        self.scans = scans
        self.candidate_views = candidate_views
        self.views = views

    def prediction(self, split):
        return first_existing(self.predictions, [
            f"{split}.json", f"detail_{split}.json", f"submit_{split}.json",
        ])

    @lru_cache(maxsize=1)
    def candidates(self):
        if self.candidate_views is None:
            raise FileNotFoundError("candidate views")
        with self.candidate_views.open(encoding="utf-8") as source:
            records = json.load(source)
        scans = {}
        for key, neighbors in records.items():
            scan, viewpoint = key.rsplit("_", 1)
            scans.setdefault(scan, {})[viewpoint] = {
                neighbor: fields[0] for neighbor, fields in neighbors.items()
                if isinstance(fields, list) and fields and type(fields[0]) is int and 0 <= fields[0] < 36
            }
        return scans

    def fixed_view(self, scan, viewpoint):
        if self.views is None:
            raise FileNotFoundError(viewpoint)
        prefix = f"{scan}_{viewpoint}_"
        number = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
        view_pattern = re.compile(re.escape(prefix) + f"({number})_({number})" + r"\.png")
        for path in sorted(self.views.glob(prefix + "*.png")):
            match = view_pattern.fullmatch(path.name)
            if match:
                heading, elevation = map(float, match.groups())
                if math.isfinite(heading) and math.isfinite(elevation):
                    try:
                        return existing_file(self.views, path.name), heading, elevation
                    except FileNotFoundError:
                        continue
        raise FileNotFoundError(viewpoint)

    def panorama(self, scan, viewpoint, asset):
        base = f"/panoramas/{scan}/{viewpoint}/"
        prefix = f"{scan}/matterport_skybox_images/{viewpoint}_skybox"
        if asset == "view.png":
            return self.fixed_view(scan, viewpoint)[0]
        if asset == "strip.jpg":
            return existing_file(self.scans, prefix + "_small.jpg")
        if asset != "index.json":
            return existing_file(self.scans, prefix + asset[0] + "_sami.jpg")
        try:
            for face in range(6):
                existing_file(self.scans, f"{prefix}{face}_sami.jpg")
            return {"faces": [base + f"{face}.jpg" for face in range(6)]}
        except FileNotFoundError:
            pass
        try:
            existing_file(self.scans, prefix + "_small.jpg")
            return {"strip": base + "strip.jpg"}
        except FileNotFoundError:
            pass
        try:
            _, heading, elevation = self.fixed_view(scan, viewpoint)
            return {"image": base + "view.png", "heading": heading, "elevation": elevation}
        except FileNotFoundError:
            return {"missing": True}

    def resource(self, route):
        """Resolve to a path for streaming or a small object for inline JSON."""
        if route.startswith("/floorplans/"):
            if self.floorplans is not None:
                return self.floorplans.resource(route)
            if re.fullmatch(r"/floorplans/[A-Za-z0-9_-]+/index\.json", route):
                return None
            raise FileNotFoundError(route)
        if route == "/":
            return existing_file(APP, "index.html")
        if re.fullmatch(r"/[A-Za-z0-9_-]+\.(?:mjs|js|css|html|svg|png|ico)", route):
            return existing_file(APP, route[1:])
        match = re.fullmatch(r"/panoramas/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)/"
                             r"(index\.json|[0-5]\.jpg|strip\.jpg|view\.png)", route)
        if match:
            return self.panorama(*match.groups())
        if self.predictions is None:
            raise FileNotFoundError(route)
        if route == "/archive/index.json":
            splits = []
            for split in SPLITS:
                try:
                    self.prediction(split)
                except FileNotFoundError:
                    continue
                splits.append(split)
            if not splits:
                raise FileNotFoundError(route)
            return {"splits": splits, "name": self.predictions.resolve().name}
        match = re.fullmatch(r"/archive/(val_seen|val_unseen)\.json", route)
        if match:
            return self.prediction(match[1])
        match = re.fullmatch(r"/archive/graphs/([A-Za-z0-9_-]+)\.json", route)
        if match:
            return existing_file(self.connectivity, f"{match[1]}_connectivity.json")
        match = re.fullmatch(r"/archive/candidates/([A-Za-z0-9_-]+)\.json", route)
        if match:
            result = self.candidates().get(match[1])
            if result is None:
                raise FileNotFoundError(route)
            return result
        match = re.fullmatch(r"/archive/(instructions|annotations)/(val_seen|val_unseen)\.json", route)
        if match:
            split = match[2]
            path = first_existing(self.annotations, [
                f"R2R_{split}_enc.json", f"R2R_{split}.json",
            ])
            result = annotation_lookup(path)
            if match[1] == "instructions":
                return {key: entry["instruction"] for key, entry in result.items()}
            return result
        raise FileNotFoundError(route)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.serve(include_body=True)

    def do_HEAD(self):
        self.serve(include_body=False)

    def serve(self, include_body):
        try:
            resource = self.server.archive.resource(urlsplit(self.path).path)
            if isinstance(resource, Path):
                content_type = mimetypes.guess_type(resource.name)[0] or "application/octet-stream"
                if resource.suffix == ".mjs":
                    content_type = "text/javascript"
                with resource.open("rb") as source:
                    self.headers_for(content_type, resource.stat().st_size)
                    if include_body:
                        shutil.copyfileobj(source, self.wfile)
            else:
                data = json.dumps(resource, ensure_ascii=False).encode("utf-8")
                self.headers_for("application/json; charset=utf-8", len(data))
                if include_body:
                    self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # Browsers can cancel a fetch when the user switches episodes.
            pass
        except FileNotFoundError:
            self.send_error(404)
        except (ValueError, TypeError, KeyError):
            self.send_error(422, "Invalid archive format")
        except OSError:
            self.send_error(500, "Unable to read file")

    def headers_for(self, mime, length):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--pred-dir", type=Path, help="Memoir preds directory")
    parser.add_argument("--connectivity-dir", type=Path, help="Matterport connectivity JSON directory")
    parser.add_argument("--annotations-dir", type=Path, help="R2R instruction JSON directory")
    parser.add_argument("--scans-dir", type=Path, help="Matterport v1/scans directory")
    parser.add_argument("--views-dir", type=Path, help="Matterport3DSimulator webgl_imgs directory")
    parser.add_argument("--candidate-views", type=Path, help="Memoir scanvp_candview_relangles.json")
    parser.add_argument("--floorplans-dir", type=Path, help="Extracted WAY floorplans directory")
    args = parser.parse_args()
    if args.scans_dir is None and os.environ.get("MATTERPORT_DATA_DIR"):
        data = Path(os.environ["MATTERPORT_DATA_DIR"]).expanduser()
        args.scans_dir = data / "v1/scans" if (data / "v1/scans").is_dir() else data
    if args.candidate_views is not None and not args.candidate_views.is_file():
        parser.error(f"Not a file: {args.candidate_views}")
    for path in (args.pred_dir, args.connectivity_dir, args.annotations_dir, args.scans_dir, args.views_dir, args.floorplans_dir):
        if path is not None and not path.is_dir():
            parser.error(f"Not a directory: {path}")

    floorplans = None
    if args.floorplans_dir is not None:
        from way_floorplans import WayFloorplans
        floorplans = WayFloorplans(args.floorplans_dir)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.archive = Archive(args.pred_dir, args.connectivity_dir, args.annotations_dir,
                                 args.scans_dir, args.candidate_views, args.views_dir, floorplans)
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
