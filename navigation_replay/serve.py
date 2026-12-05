"""Serve the navigation replay and optional read-only Memoir archives on localhost."""

import argparse
import json
import mimetypes
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


APP = Path(__file__).resolve().parent
SPLITS = ("val_seen", "val_unseen")


def existing_file(directory, name):
    """All callers provide a single validated basename. Keep symlinks inside their root."""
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


def instruction_lookup(path):
    with path.open(encoding="utf-8") as source:
        rows = json.load(source)
    instructions = {}
    for row in rows:
        for index, instruction in enumerate(row["instructions"]):
            if not isinstance(instruction, str):
                raise ValueError("Invalid R2R instruction")
            instructions[f"{row['path_id']}_{index}"] = instruction
    return instructions


class Archive:
    def __init__(self, predictions=None, connectivity=None, annotations=None):
        self.predictions = predictions
        self.connectivity = connectivity
        self.annotations = annotations

    def prediction(self, split):
        return first_existing(self.predictions, [
            f"{split}.json", f"detail_{split}.json", f"submit_{split}.json",
        ])

    def resource(self, route):
        """Resolve to a path for streaming or a small object for inline JSON."""
        if route == "/":
            return existing_file(APP, "index.html")
        if re.fullmatch(r"/[A-Za-z0-9_-]+\.(?:mjs|js|css|html|svg|png|ico)", route):
            return existing_file(APP, route[1:])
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
        match = re.fullmatch(r"/archive/instructions/(val_seen|val_unseen)\.json", route)
        if match:
            split = match[1]
            path = first_existing(self.annotations, [
                f"R2R_{split}_enc.json", f"R2R_{split}.json",
            ])
            return instruction_lookup(path)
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
    args = parser.parse_args()
    for path in (args.pred_dir, args.connectivity_dir, args.annotations_dir):
        if path is not None and not path.is_dir():
            parser.error(f"Not a directory: {path}")

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.archive = Archive(args.pred_dir, args.connectivity_dir, args.annotations_dir)
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
