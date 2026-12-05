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

    def test_annotations_and_candidate_view_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root / "candidates.json"
            table.write_text(json.dumps({"scan_A": {"B": [19, 0.4, -0.2, 0.7], "C": [36]}}))
            (root / "R2R_val_seen.json").write_text(json.dumps([{
                "path_id": 9, "instructions": ["walk"], "heading": 1.8, "scan": "scan", "path": ["A", "B"]
            }]))
            archive = serve.Archive(root, annotations=root, candidate_views=table)
            self.assertEqual(archive.resource("/archive/annotations/val_seen.json")["9_0"],
                             {"instruction": "walk", "heading": 1.8, "scan": "scan", "viewpoint": "A", "path": ["A", "B"]})
            self.assertEqual(archive.resource("/archive/candidates/scan.json"), {"A": {"B": 19}})
            with self.assertRaises(FileNotFoundError):
                archive.resource("/archive/candidates/missing.json")

    def test_panorama_alternatives_and_fixed_photo_match_without_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scans = root / "scans"
            directory = scans / "room/matterport_skybox_images"
            directory.mkdir(parents=True)
            views = root / "imgs"
            views.mkdir()
            archive = serve.Archive(scans=scans, views=views)
            base = "/panoramas/room/abc/"
            url = base + "index.json"
            (views / "room_abcdef_0.1_0.png").touch()
            (views / "other_abc_0.1_0.png").touch()
            self.assertEqual(archive.resource(url), {"missing": True})
            photo = views / "room_abc_0.7_-1.8e-05.png"
            photo.touch()
            (views / "room_abc_0.8_0.png").touch()
            self.assertEqual(archive.resource(url), {"image": base + "view.png", "heading": 0.7,
                                                     "elevation": -1.8e-05})
            self.assertEqual(archive.resource(base + "view.png"), photo.resolve())
            strip = directory / "abc_skybox_small.jpg"
            strip.touch()
            self.assertEqual(archive.resource(url), {"strip": base + "strip.jpg"})
            self.assertEqual(archive.resource(base + "strip.jpg"), strip.resolve())
            for face in range(6):
                (directory / f"abc_skybox{face}_sami.jpg").touch()
            manifest = archive.resource(url)
            self.assertEqual(manifest, {"faces": [base + f"{face}.jpg" for face in range(6)]})
            for index, face_url in enumerate(manifest["faces"]):
                self.assertEqual(archive.resource(face_url).name, f"abc_skybox{index}_sami.jpg")
            (directory / "abc_skybox0_sami.jpg").unlink()
            self.assertEqual(archive.resource(url), {"strip": base + "strip.jpg"})

    def test_panorama_cannot_follow_files_outside_configured_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            assets.mkdir()
            outside = root / "outside.jpg"
            outside.touch()
            images = assets / "room/matterport_skybox_images"
            images.mkdir(parents=True)
            (images / "A_skybox_small.jpg").symlink_to(outside)
            (assets / "room_A_0.1_0.png").symlink_to(outside)
            archive = serve.Archive(scans=assets, views=assets)
            self.assertEqual(archive.resource("/panoramas/room/A/index.json"), {"missing": True})
            for route in ("/panoramas/room/A/strip.jpg", "/panoramas/room/A/view.png",
                          "/panoramas/../A/index.json", "/panoramas/room/A/6.jpg",
                          "/panoramas/room/A/%2e%2e"):
                with self.subTest(route=route), self.assertRaises(FileNotFoundError):
                    archive.resource(route)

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
