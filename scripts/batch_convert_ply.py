"""Batch-convert PLY point clouds -> Plotly JSON for the website.

Processes every dataset under <dense_16_view_root>, converts each .ply to a
Plotly-compatible JSON, and writes everything (JSON + input-view thumbnails +
manifests) to <output_root>/<dataset>/.

Layout produced:
    <output_root>/
        manifest.json                          # top-level: datasets + scene counts
        130_ETH3DWAI/
            <scene>_<eval>_3d_pointcloud_<method>.json
            inputs/<scene>_<eval>_images.png
            scenes_manifest.json
        300_PandaSetWAI/ ...
        300_ScanNetPPWAI/ ...

A "scene" id is <scene_folder>_<eval_id>, e.g. "09c1414f1b_0004".
Methods (per scene/eval): gt, g_ray_pred, da3_csfm_pred,
da3_nested_csfm_pred, mapa_csfm_pred, vggt_omega_pred.

Usage:
    python scripts/batch_convert_ply.py
    python scripts/batch_convert_ply.py --max-points 80000 --dtype f4
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from ply_to_plotly_json import DTYPE_MAP, build_layout, encode_bdata

DEFAULT_ROOT = Path(
    "/home/ubuntu20/zhangShuo/Depth/map-anything/scripts/analysis/"
    "output_best_scenes_heterogeneity/dense_16_view"
)
REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO / "assets" / "pointclouds"

METHODS = [
    "gt",
    "g_ray_pred",
    "da3_csfm_pred",
    "da3_nested_csfm_pred",
    "mapa_csfm_pred",
    "mapa_24v_pred",
    "vggt_omega_pred",
    "vggt_pred",
]


def load_ply(path: Path):
    pcd = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(pcd.points, dtype=np.float64)
    rgb = None
    if pcd.has_colors():
        rgb = (np.asarray(pcd.colors) * 255.0).round().clip(0, 255).astype(np.uint8)
    return xyz, rgb


def downsample(xyz, rgb, max_points):
    """Uniformly subsample to at most max_points using evenly-spaced indices.

    Returns (xyz, rgb, downsampled: bool).
    """
    n = xyz.shape[0]
    if max_points is None or n <= max_points:
        return xyz, rgb, False
    idx = np.linspace(0, n - 1, max_points).round().astype(np.int64)
    xyz = xyz[idx]
    if rgb is not None:
        rgb = rgb[idx]
    return xyz, rgb, True


def build_trace(xyz, rgb, dtype_key, size, opacity):
    trace = {
        "type": "scatter3d",
        "mode": "markers",
        "x": encode_bdata(xyz[:, 0], dtype_key),
        "y": encode_bdata(xyz[:, 1], dtype_key),
        "z": encode_bdata(xyz[:, 2], dtype_key),
        "marker": {"size": size, "opacity": opacity},
    }
    if rgb is not None:
        trace["marker"]["color"] = [
            f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb
        ]
    return trace


def convert_one(ply_path, out_json, dtype_key, max_points, size, opacity):
    xyz, rgb = load_ply(ply_path)
    n_orig = xyz.shape[0]
    xyz, rgb, downsampled = downsample(xyz, rgb, max_points)
    n_final = xyz.shape[0]
    trace = build_trace(xyz, rgb, dtype_key, size, opacity)
    config = {"data": [trace], "layout": build_layout()}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(config, f)
    return n_orig, n_final, downsampled


def parse_ply_name(stem: str):
    """eval_0004_gt -> ('0004', 'gt'); eval_0004_g_ray_pred -> ('0004','g_ray_pred')."""
    parts = stem.split("_")
    eval_id = parts[1]
    method = "_".join(parts[2:])
    return eval_id, method


def process_dataset(ds_dir: Path, out_dir: Path, dtype_key, max_points, size, opacity,
                    dataset_name: str = None):
    pc_dir = ds_dir / "pointclouds"
    if not pc_dir.is_dir():
        print(f"  (no pointclouds/ dir, skipping)")
        return None

    name = dataset_name or ds_dir.name
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    ply_files = sorted(pc_dir.rglob("*.ply"))
    scenes = {}  # scene_id -> {methods:set, image:Path/None}
    n_json = n_img = 0
    n_downsampled = 0

    for i, ply in enumerate(ply_files, 1):
        scene_folder = ply.parent.name
        eval_id, method = parse_ply_name(ply.stem)
        if method not in METHODS:
            print(f"    skip unknown method: {ply.name}")
            continue
        scene_id = f"{scene_folder}_{eval_id}"
        sc = scenes.setdefault(scene_id, {"methods": set(), "image": None})

        out_json = out_dir / f"{scene_id}_3d_pointcloud_{method}.json"
        n_orig, n_final, downsampled = convert_one(ply, out_json, dtype_key, max_points, size, opacity)
        sc["methods"].add(method)
        n_json += 1
        if downsampled:
            n_downsampled += 1
        tag = f"downsampled {n_orig}->{n_final}" if downsampled else f"no downsample ({n_orig})"
        print(f"    [{i:>3}/{len(ply_files)}] {scene_id}_{method}: {n_orig} pts -> {n_final} pts  ({tag})")

        img = ply.parent / f"eval_{eval_id}_images.png"
        if img.exists() and sc["image"] is None:
            idst = inputs_dir / f"{scene_id}_images.png"
            shutil.copyfile(img, idst)
            sc["image"] = f"./assets/pointclouds/{name}/inputs/{scene_id}_images.png"
            n_img += 1

    manifest = []
    for scene_id in sorted(scenes):
        s = scenes[scene_id]
        manifest.append({
            "id": scene_id,
            "image": s["image"],
            "methods": sorted(s["methods"]),
            "missing": [m for m in METHODS if m not in s["methods"]],
        })
    (out_dir / "scenes_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"  {n_json} JSON, {n_img} images, {len(scenes)} scenes, "
          f"{n_downsampled}/{n_json} clouds downsampled -> {out_dir}")
    return manifest


def parse_extra_spec(spec: str):
    """Parse 'path' or 'path:Name' into (Path, output_name)."""
    if ":" in spec:
        path_str, name = spec.rsplit(":", 1)
        return Path(path_str), name
    p = Path(spec)
    return p, p.name


def main():
    ap = argparse.ArgumentParser(description="Batch convert PLY -> Plotly JSON (multi-dataset)")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="dense_16_view root dir")
    ap.add_argument("--output", "-o", default=str(DEFAULT_OUTPUT), help="output root (default assets/pointclouds)")
    ap.add_argument("--datasets", nargs="*", default=None, help="subset of datasets under --root (default: all)")
    ap.add_argument("--skip-root", action="store_true",
                    help="Do not process datasets under --root (only --extra)")
    ap.add_argument("--extra", nargs="*", default=None,
                    help="Extra dataset dirs outside --root. Each item is PATH or PATH:Name "
                         "(e.g. /path/to/output_best_scenes_pandaset_6cam:PandaSet6Cam)")
    ap.add_argument("--max-points", type=int, default=80000, help="max points per cloud (0 = no limit)")
    ap.add_argument("--dtype", choices=list(DTYPE_MAP.keys()), default="f4")
    ap.add_argument("--size", type=float, default=1)
    ap.add_argument("--opacity", type=float, default=1.0)
    args = ap.parse_args()

    root = Path(args.root)
    out_root = Path(args.output)
    max_points = args.max_points if args.max_points and args.max_points > 0 else None

    jobs = []  # list of (ds_dir, out_name)

    if not args.skip_root:
        if not root.is_dir():
            raise SystemExit(f"Root not found: {root}")
        if args.datasets:
            ds_dirs = [root / d for d in args.datasets]
        else:
            ds_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
        for d in ds_dirs:
            jobs.append((d, d.name))

    if args.extra:
        for spec in args.extra:
            ds_dir, name = parse_extra_spec(spec)
            jobs.append((ds_dir, name))

    if not jobs:
        raise SystemExit("No datasets to process. Check --root / --datasets / --extra.")

    print(f"Root  : {root}" + (" (skipped)" if args.skip_root else ""))
    print(f"Output: {out_root}")
    print(f"Jobs  : {[(str(d), n) for d, n in jobs]}\n")

    t0 = time.time()
    for ds_dir, name in jobs:
        print(f"== {name} ({ds_dir}) ==")
        if not ds_dir.is_dir():
            print(f"  (dir not found, skipping)")
            continue
        out_dir = out_root / name
        process_dataset(ds_dir, out_dir, args.dtype, max_points, args.size, args.opacity,
                        dataset_name=name)

    out_root.mkdir(parents=True, exist_ok=True)
    # Build the top-level manifest from ALL dataset dirs on disk that have a
    # scenes_manifest.json, so running a subset with --datasets never drops
    # other datasets from the manifest.
    top_manifest = []
    for ds_out in sorted(p for p in out_root.iterdir() if p.is_dir()):
        smf = ds_out / "scenes_manifest.json"
        if not smf.exists():
            continue
        scenes = json.loads(smf.read_text())
        top_manifest.append({
            "dataset": ds_out.name,
            "n_scenes": len(scenes),
            "n_methods_per_scene": len(METHODS),
            "scenes": [m["id"] for m in scenes],
        })
    (out_root / "manifest.json").write_text(json.dumps(top_manifest, indent=2))
    print(f"\nDone in {time.time()-t0:.1f}s. Top manifest: {out_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
