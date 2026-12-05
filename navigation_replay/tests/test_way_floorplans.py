import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path


module = importlib.util.spec_from_file_location(
    "way_floorplans", Path(__file__).resolve().parents[1] / "way_floorplans.py"
)
way = importlib.util.module_from_spec(module)
module.loader.exec_module(way)


class FloorplanTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "floorplans"
        self.root.mkdir()
        self.image = self.root / "floor_0/scan_0.png"
        self.image.parent.mkdir()
        # Only the PNG signature and IHDR dimensions are needed for a manifest.
        self.image.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 900, 400))
        (self.root / "allScans_Node2pix.json").write_text(json.dumps({
            "scan": {
                "vp": [[810, 381], [-12.1, 1.0], 0],
                "upstairs": [[22, 7], [3, 4], 1],
                "off_image": [[620, -21], [3, 4], 0],
            }
        }))
        self.maps = way.WayFloorplans(self.root)

    def test_native_pixels_without_axis_swap_or_missing_floor_images(self):
        data = self.maps.resource("/floorplans/scan/index.json")
        self.assertEqual(data["nodes"], {"vp": {"floor": "0", "x": 810, "y": 381}})
        self.assertEqual(data["floors"], {
            "0": {"url": "/floorplans/scan/0.png", "width": 900, "height": 400}
        })
        self.assertEqual(self.maps.resource(data["floors"]["0"]["url"]), self.image.resolve())
        with self.assertRaises(FileNotFoundError):
            self.maps.resource("/floorplans/scan/1.png")

    def test_missing_and_escaping_files(self):
        for route in ("/floorplans/scan/../scan/0.png", "/floorplans/%2e%2e/0.png",
                      "/floorplans/unknown/index.json", "/floorplans/scan/-9.png"):
            with self.subTest(route=route), self.assertRaises(FileNotFoundError):
                self.maps.resource(route)
        outside = self.root.parent / "outside.png"
        self.image.rename(outside)
        self.image.symlink_to(outside)
        for route in ("/floorplans/scan/index.json", "/floorplans/scan/0.png"):
            with self.subTest(route=route), self.assertRaises(FileNotFoundError):
                self.maps.resource(route)

    def test_broken_image_fails_without_fabricating_dimensions(self):
        self.image.write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            self.maps.resource("/floorplans/scan/index.json")


if __name__ == "__main__":
    unittest.main()
