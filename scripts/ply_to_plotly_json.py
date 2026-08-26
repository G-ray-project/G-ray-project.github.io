"""Convert a PLY point cloud into the Plotly JSON format used by index.html.

Output JSON layout (compatible with assets/stereo/*_3d_pointcloud_*.json):
    {
      "data": [
        {
          "type": "scatter3d",
          "mode": "markers",
          "x": {"bdata": "<base64>", "dtype": "f4"},
          "y": {"bdata": "<base64>", "dtype": "f4"},
          "z": {"bdata": "<base64>", "dtype": "f4"},
          "marker": {"color": ["rgb(r,g,b)", ...], "opacity": 1.0, "size": 1}
        }
      ],
      "layout": { ... plotly layout ... }
    }

The frontend (index.html -> decodeBdata) supports dtype in {f4, f8, i4, u1},
so f4 (float32) is used by default to keep the file small.

Usage:
    python ply_to_plotly_json.py input.ply -o assets/stereo/0001_3d_pointcloud_pred_gt.json
    python ply_to_plotly_json.py input.ply --max-points 100000 --dtype f8 --size 1
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import open3d as o3d

DTYPE_MAP = {
    "f4": (np.float32, "f4"),
    "f8": (np.float64, "f8"),
}


def encode_bdata(arr: np.ndarray, dtype_key: str) -> dict:
    """Encode a numeric array as {bdata: base64, dtype: key} for Plotly."""
    np_dtype, plotly_dtype = DTYPE_MAP[dtype_key]
    arr = np.ascontiguousarray(arr).astype(np_dtype)
    b64 = base64.b64encode(arr.tobytes()).decode("ascii")
    return {"bdata": b64, "dtype": plotly_dtype}


def load_ply(path: str):
    """Read PLY with open3d. Returns (xyz: Nx3, rgb: Nx3 uint8 or None)."""
    pcd = o3d.io.read_point_cloud(str(path))
    xyz = np.asarray(pcd.points, dtype=np.float64)
    rgb = None
    if pcd.has_colors():
        rgb = (np.asarray(pcd.colors) * 255.0).round().clip(0, 255).astype(np.uint8)
    return xyz, rgb


def downsample(xyz, rgb, max_points):
    n = xyz.shape[0]
    if max_points is None or n <= max_points:
        return xyz, rgb
    idx = np.random.default_rng(0).choice(n, size=max_points, replace=False)
    xyz = xyz[idx]
    if rgb is not None:
        rgb = rgb[idx]
    return xyz, rgb


def build_trace(xyz, rgb, dtype_key, size, opacity):
    trace = {
        "type": "scatter3d",
        "mode": "markers",
        "x": encode_bdata(xyz[:, 0], dtype_key),
        "y": encode_bdata(xyz[:, 1], dtype_key),
        "z": encode_bdata(xyz[:, 2], dtype_key),
        "marker": {
            "size": size,
            "opacity": opacity,
        },
    }
    if rgb is not None:
        trace["marker"]["color"] = [
            f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb
        ]
    return trace


def build_layout():
    # The frontend overrides scene/camera, so a minimal layout is enough.
    return {
        "autosize": True,
        "margin": {"l": 0, "r": 0, "t": 0, "b": 0},
        "scene": {
            "aspectmode": "data",
            "xaxis": {"visible": False},
            "yaxis": {"visible": False},
            "zaxis": {"visible": False},
            "camera": {"eye": {"x": 0.8, "y": 1.12, "z": 0.08}},
        },
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
    }


def main():
    ap = argparse.ArgumentParser(description="Convert PLY -> Plotly JSON for index.html")
    ap.add_argument("input", help="Input .ply file")
    ap.add_argument("-o", "--output", help="Output .json path (default: same stem as input)")
    ap.add_argument("--max-points", type=int, default=200000,
                    help="Randomly downsample to at most this many points (0 = no limit)")
    ap.add_argument("--dtype", choices=list(DTYPE_MAP.keys()), default="f4",
                    help="Numeric dtype for x/y/z binary encoding (default f4)")
    ap.add_argument("--size", type=float, default=1, help="Marker size (default 1)")
    ap.add_argument("--opacity", type=float, default=1.0, help="Marker opacity (default 1.0)")
    args = ap.parse_args()

    max_points = args.max_points if args.max_points and args.max_points > 0 else None

    xyz, rgb = load_ply(args.input)
    print(f"Loaded {xyz.shape[0]} points from {args.input}"
          + (f" with colors" if rgb is not None else " (no colors)"))

    xyz, rgb = downsample(xyz, rgb, max_points)
    print(f"Final point count: {xyz.shape[0]}")

    trace = build_trace(xyz, rgb, args.dtype, args.size, args.opacity)
    config = {"data": [trace], "layout": build_layout()}

    out = args.output or str(Path(args.input).with_suffix(".json"))
    with open(out, "w") as f:
        json.dump(config, f)

    print(f"Saved: {out}  ({Path(out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
