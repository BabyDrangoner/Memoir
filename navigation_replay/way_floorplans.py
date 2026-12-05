"""Read registered per-floor PNG maps from the WAY v1.0 floorplans release."""

import json
import re
import struct
from functools import cached_property
from pathlib import Path


class WayFloorplans:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def _file(self, relative):
        path = (self.root / relative).resolve()
        if self.root not in path.parents or not path.is_file():
            raise FileNotFoundError(relative)
        return path

    @cached_property
    def _catalog(self):
        with self._file("allScans_Node2pix.json").open(encoding="utf-8") as src:
            catalog = json.load(src)
        if not isinstance(catalog, dict):
            raise ValueError("Invalid WAY node-to-pixel catalog")
        return catalog

    def _image(self, scan, level):
        return self._file(f"floor_{level}/{scan}_{level}.png")

    @staticmethod
    def _size(image):
        with image.open("rb") as src:
            header = src.read(24)
        if len(header) < 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise ValueError(f"Invalid floorplan PNG: {image.name}")
        width, height = struct.unpack(">II", header[16:24])
        if not width or not height:
            raise ValueError(f"Invalid floorplan dimensions: {image.name}")
        return width, height

    def _index(self, scan):
        rows = self._catalog.get(scan)
        if not rows:
            raise FileNotFoundError(scan)
        if not isinstance(rows, dict):
            raise ValueError("Invalid WAY scan registration")
        floors, nodes = {}, {}
        absent = set()
        for viewpoint, row in rows.items():
            # WAY stores [pixel XY, mesh XY, level]. The PNG and pixel coordinates
            # use the same top-left origin; there is no world-to-pixel estimate.
            if not isinstance(row, list) or len(row) != 3 or type(row[2]) is not int:
                raise ValueError("Invalid WAY viewpoint registration")
            point, _, level = row
            floor = str(level)
            if floor in absent:
                continue
            if floor not in floors:
                try:
                    image = self._image(scan, level)
                except FileNotFoundError:
                    absent.add(floor)
                    continue
                w, h = self._size(image)
                floors[floor] = {"url": f"/floorplans/{scan}/{floor}.png", "width": w, "height": h}
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError("Invalid WAY pixel coordinates")
            x, y = point
            if type(x) not in (float, int) or type(y) not in (float, int):
                raise ValueError(f"Invalid WAY pixel coordinates for {viewpoint}")
            # The release includes an off-image annotation in cV4RVeZvu5T.
            # Other viewpoints on that floor still have valid registrations.
            if not (0 <= x < floors[floor]["width"] and 0 <= y < floors[floor]["height"]):
                continue
            nodes[viewpoint] = {"floor": floor, "x": x, "y": y}
        if not floors:
            raise FileNotFoundError(scan)
        return {"floors": floors, "nodes": nodes}

    def resource(self, route):
        match = re.fullmatch(r"/floorplans/([a-zA-Z0-9_-]+)/(index\.json|(-?\d+)\.png)", route)
        if not match:
            raise FileNotFoundError(route)
        scan, _, level = match.groups()
        return self._index(scan) if level is None else self._image(scan, level)
