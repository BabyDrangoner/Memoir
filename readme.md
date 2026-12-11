# IR2R navigation experiments

[Experiment reports](results/README.md) · [Navigation replay](navigation_replay/README.md)

## World-model comparison (Table II)

![IR2R Table II. H14 t-nDTW is 61.22 on Val Seen and 36.44 on Val Unseen. Scoring all visited viewpoints gives 68.11 and 69.46.](results/20261130-table-ii-multiseed/table-ii.png)

Across seeds 0, 1, and 2, H14 with cross-instruction memory averages **81.21% SR and 75.88% SPL** on Val Seen and **80.97% SR and 77.23% SPL** on Val Unseen. U08 averages 73.69% SR and 68.46% SPL on Val Seen and 78.29% SR and 73.92% SPL on Val Unseen. [Full table](results/20261130-table-ii-multiseed/table-ii.md) · [Per-seed results](results/20261130-table-ii-multiseed/per-seed.tsv) · [U08 code](experiments/u08/README.md)

On Val Unseen, H14 scores **36.44 t-nDTW** under the Table II convention of taking the first viewpoint of each movement segment. Scoring every visited viewpoint on the same trajectories gives **69.46** for each of the three seeds. [Offline scoring code and results](results/20261207-h14-memory-table2/README.md)

The [single-H14 navigation code](experiments/h14-memory/README.md) adds a cross-instruction panorama cache to frozen ScaleVLN-H14. The memory-only configuration achieved 80.97% SR and 77.23% SPL on IR2R val_unseen (2,349 instructions, batch 8, seed 0). [Configuration and evaluated source hashes](experiments/h14-memory/release.json)

## Table II rendering skill

The reusable [memoir-table2 skill](skills/memoir-table2/SKILL.md) includes the table layout, JSON input schema, renderer, and an example using archived navigation results. It produces a Methods column and grouped Val Seen / Val Unseen metrics in PNG, vector PDF, and Markdown. The example is illustrative; use the checkpoints and metrics selected for your experiment.

From the repository root:

```bash
python skills/memoir-table2/scripts/render_table.py \
  skills/memoir-table2/assets/example.json \
  --output outputs/table-ii --formats png,pdf,md
```

PNG/PDF rendering requires Matplotlib (`python -m pip install matplotlib`). Markdown-only output (`--formats md`) uses the Python standard library. For tables with Chinese text, provide a suitable installed font with `--font /path/to/font.ttf`. To keep a white background and emphasize selected values only, omit row-level `highlight` and set `"bold": true` on the desired cells. For the current project style, mark each column's best value only among the user's methods (minimum TL/NE; maximum nDTW/SR/SPL/t-nDTW; include ties), leaving author baseline rows outside that comparison unless requested. The renderer uses explicit input flags; it does not infer winners. See the [input reference](skills/memoir-table2/references/input.md) for details.
