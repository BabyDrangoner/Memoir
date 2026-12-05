import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


module = importlib.util.spec_from_file_location(
    "replay_serve", Path(__file__).resolve().parents[1] / "serve.py"
)
serve = importlib.util.module_from_spec(module)
module.loader.exec_module(serve)


class ArchiveTest(unittest.TestCase):
    def test_split_discovery_and_native_file_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = serve.Archive(root)
            for name in ("submit_val_seen.json", "val_seen.json", "detail_val_unseen.json"):
                (root / name).write_text("[]")
            self.assertEqual(archive.resource("/archive/index.json")["splits"], list(serve.SPLITS))
            self.assertEqual(archive.resource("/archive/val_seen.json").name, "val_seen.json")
            self.assertEqual(archive.resource("/archive/val_unseen.json").name, "detail_val_unseen.json")

    def test_graph_and_instruction_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = root / "abc123_connectivity.json"
            graph.write_text("[]")
            annotation = root / "R2R_val_seen_enc.json"
            annotation.write_text(json.dumps([{"path_id": 9, "instructions": ["turn", "walk"]}]))
            archive = serve.Archive(root, root, root)
            self.assertEqual(archive.resource("/archive/graphs/abc123.json"), graph.resolve())
            self.assertEqual(archive.resource("/archive/instructions/val_seen.json"),
                             {"9_0": "turn", "9_1": "walk"})
            with self.assertRaises(FileNotFoundError):
                archive.resource("/archive/instructions/val_unseen.json")

    def test_absent_archive_traversal_and_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subdir = root / "preds"
            subdir.mkdir()
            (root / "private.json").write_text("[]")
            (subdir / "val_seen.json").symlink_to(root / "private.json")
            archive = serve.Archive(subdir)
            for route in ("/archive/index.json", "/archive/val_seen.json",
                          "/archive/graphs/../../private.json", "/serve.py", "/tests/", "/../"):
                with self.subTest(route=route), self.assertRaises(FileNotFoundError):
                    archive.resource(route)
            self.assertEqual(serve.Archive().resource("/"), serve.APP / "index.html")
            with self.assertRaises(FileNotFoundError):
                serve.Archive().resource("/archive/index.json")


if __name__ == "__main__":
    unittest.main()
