"""Geospatial utilities for reading Taxi Zones / Community Areas and fast spatial joins."""

import json
import struct
import zipfile
from typing import Dict, List, Tuple

import numpy as np
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Point, Polygon, shape
from shapely.strtree import STRtree


def load_brooklyn_67_zones(zip_path: str) -> Tuple[List[int], List[Polygon]]:
    """
    Load the 67 NYC Taxi Zones for Brooklyn (61 Brooklyn zones + 6 bordering Queens zones
    that intersect the Brooklyn borough boundary, matching DualRisk Table I N_v=67).
    Transforms polygons from EPSG:2263 (NAD83 NY Long Island ft) to WGS84 (EPSG:4326 lon/lat).
    Returns sorted (zone_ids, polygons_wgs84).
    """
    with zipfile.ZipFile(zip_path) as z:
        dbf = z.open("taxi_zones/taxi_zones.dbf").read()
        shp = z.open("taxi_zones/taxi_zones.shp").read()

    num_rec = struct.unpack("<I", dbf[4:8])[0]
    hdr_len = struct.unpack("<H", dbf[8:10])[0]
    rec_len = struct.unpack("<H", dbf[10:12])[0]
    fields = []
    pos = 32
    while dbf[pos] != 0x0D:
        name = dbf[pos : pos + 11].split(b"\x00")[0].decode("ascii", "ignore")
        flen = dbf[pos + 16]
        fields.append((name, flen))
        pos += 32

    transformer = Transformer.from_crs("EPSG:2263", "EPSG:4326", always_xy=True)

    rows = []
    p = 100
    for i in range(num_rec):
        rec = dbf[hdr_len + i * rec_len : hdr_len + (i + 1) * rec_len]
        off = 1
        row = {}
        for name, flen in fields:
            row[name] = rec[off : off + flen].decode("latin1").strip()
            off += flen
        _, content_len = struct.unpack(">II", shp[p : p + 8])
        p += 8
        rec_bytes = shp[p : p + content_len * 2]
        p += content_len * 2
        stype = struct.unpack("<I", rec_bytes[0:4])[0]
        if stype == 5:
            num_parts, num_pts = struct.unpack("<II", rec_bytes[36:44])
            parts = list(struct.unpack(f"<{num_parts}I", rec_bytes[44 : 44 + 4 * num_parts])) + [num_pts]
            poff = 44 + 4 * num_parts
            pts = [
                struct.unpack("<dd", rec_bytes[poff + 16 * k : poff + 16 * (k + 1)])
                for k in range(num_pts)
            ]
            polys = [Polygon(pts[parts[j] : parts[j + 1]]) for j in range(num_parts)]
            geom_2263 = (MultiPolygon(polys) if len(polys) > 1 else polys[0]).buffer(0)

            # Transform to WGS84
            xs, ys = zip(*pts)
            lons, lats = transformer.transform(xs, ys)
            pts_wgs = list(zip(lons, lats))
            polys_wgs = [Polygon(pts_wgs[parts[j] : parts[j + 1]]) for j in range(num_parts)]
            geom_wgs = (MultiPolygon(polys_wgs) if len(polys_wgs) > 1 else polys_wgs[0]).buffer(0)
        else:
            geom_2263 = None
            geom_wgs = None

        row["geom_2263"] = geom_2263
        row["geom_wgs84"] = geom_wgs
        row["loc_id"] = int(row["LocationID"])
        rows.append(row)

    bk_rows = [r for r in rows if r["borough"] == "Brooklyn"]
    bk_union = bk_rows[0]["geom_2263"]
    for r in bk_rows[1:]:
        bk_union = bk_union.union(r["geom_2263"])
    bk_union = bk_union.buffer(0)

    bk67_rows = [r for r in rows if r["geom_2263"] is not None and r["geom_2263"].intersects(bk_union)]
    # Deduplicate by loc_id just in case, sort by loc_id
    by_id: Dict[int, dict] = {}
    for r in bk67_rows:
        lid = r["loc_id"]
        if lid not in by_id:
            by_id[lid] = r
        else:
            by_id[lid]["geom_wgs84"] = by_id[lid]["geom_wgs84"].union(r["geom_wgs84"]).buffer(0)

    sorted_ids = sorted(by_id.keys())
    assert len(sorted_ids) == 67, f"Expected 67 Brooklyn zones, got {len(sorted_ids)}"
    polygons = [by_id[lid]["geom_wgs84"] for lid in sorted_ids]
    return sorted_ids, polygons


def load_chicago_77_areas(geojson_path: str) -> Tuple[List[int], List[Polygon]]:
    """Load the 77 Chicago Community Areas sorted by area_numbe (1..77)."""
    with open(geojson_path, "r") as f:
        gj = json.load(f)
    by_id = {}
    for feat in gj["features"]:
        aid = int(feat["properties"]["area_numbe"])
        by_id[aid] = shape(feat["geometry"]).buffer(0)
    sorted_ids = sorted(by_id.keys())
    assert len(sorted_ids) == 77, f"Expected 77 Chicago community areas, got {len(sorted_ids)}"
    return sorted_ids, [by_id[aid] for aid in sorted_ids]


def map_points_to_regions(
    lons: np.ndarray, lats: np.ndarray, polygons: List[Polygon]
) -> np.ndarray:
    """
    Map arrays of (lon, lat) coordinates to region indices [0, N_v - 1], or -1 if outside.
    Uses Shapely STRtree for fast vectorized spatial indexing.
    """
    tree = STRtree(polygons)
    pts = [Point(float(x), float(y)) for x, y in zip(lons, lats)]
    out = np.full(len(pts), -1, dtype=np.int32)

    # Batch query with predicate="intersects"
    pt_idx, poly_idx = tree.query(pts, predicate="intersects")
    # Keep first matching polygon per point
    for i, j in zip(pt_idx, poly_idx):
        if out[i] == -1:
            out[i] = int(j)
    return out


def build_road_adjacency_matrix(n_road_conn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct road adjacency matrix A (Eq. 11) and symmetric normalized A_hat_norm (Eq. 12).
      A_{i,j} = exp(N_{i,j}^{road} / sigma^{road}) for i != j and N_{i,j}^{road} > 0, else 0.
      A_hat = A + I_{N_v}
      A_hat_norm = D_hat^{-1/2} A_hat D_hat^{-1/2}
    """
    n_v = n_road_conn.shape[0]
    off_diag = n_road_conn.copy().astype(np.float64)
    np.fill_diagonal(off_diag, 0.0)

    # Standard deviation over connected road segment counts (or all off-diagonal)
    nonzero_vals = off_diag[off_diag > 0]
    sigma = float(np.std(nonzero_vals)) if len(nonzero_vals) > 0 else 1.0
    sigma = max(sigma, 1e-6)

    adj = np.zeros((n_v, n_v), dtype=np.float64)
    mask = off_diag > 0
    adj[mask] = np.exp(off_diag[mask] / sigma)

    adj_hat = adj + np.eye(n_v, dtype=np.float64)
    deg = np.sum(adj_hat, axis=1)
    deg_inv_sqrt = np.power(np.maximum(deg, 1e-12), -0.5)
    d_mat = np.diag(deg_inv_sqrt)
    adj_norm = d_mat @ adj_hat @ d_mat

    return adj.astype(np.float32), adj_norm.astype(np.float32)

