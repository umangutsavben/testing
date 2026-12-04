"""Preprocess Brooklyn (2021) raw open data into DualRisk tensors (X, Y, N, A, tod, dow)."""

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely.geometry import LineString, shape
from shapely.strtree import STRtree

from src.data.geo_utils import (
    build_road_adjacency_matrix,
    load_brooklyn_67_zones,
    map_points_to_regions,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(REPO_ROOT, "data", "raw", "brooklyn")
OUT_PATH = os.path.join(REPO_ROOT, "data", "processed", "brooklyn_2021.npz")


def process_accidents(polygons) -> tuple[np.ndarray, np.ndarray, int]:
    path = os.path.join(RAW_DIR, "nyc_crashes_2021.csv")
    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=["latitude", "longitude", "crash_date", "crash_time"]).copy()
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df[
        (df["latitude"] > 40.45)
        & (df["latitude"] < 40.95)
        & (df["longitude"] > -74.15)
        & (df["longitude"] < -73.70)
    ].copy()

    zone_idx = map_points_to_regions(
        df["longitude"].to_numpy(), df["latitude"].to_numpy(), polygons
    )
    df["zone_idx"] = zone_idx
    df = df[df["zone_idx"] >= 0].copy()

    # Parse timestamp
    dt_str = df["crash_date"].astype(str).str.slice(0, 10) + " " + df["crash_time"].astype(str)
    ts = pd.to_datetime(dt_str, errors="coerce")
    t_start = pd.Timestamp("2021-01-01 00:00:00")
    hr = ((ts - t_start).dt.total_seconds() // 3600).astype("Int64")
    valid = hr.notna() & (hr >= 0) & (hr < 8760)
    df = df[valid].copy()
    hr_arr = hr[valid].to_numpy(dtype=np.int64)
    z_arr = df["zone_idx"].to_numpy(dtype=np.int64)

    killed = pd.to_numeric(df["number_of_persons_killed"], errors="coerce").fillna(0).to_numpy()
    injured = pd.to_numeric(df["number_of_persons_injured"], errors="coerce").fillna(0).to_numpy()
    sev = np.ones(len(df), dtype=np.float32)
    sev[injured > 0] = 2.0
    sev[killed > 0] = 3.0

    y = np.zeros((8760, 67), dtype=np.float32)
    n = np.zeros((8760, 67), dtype=np.int32)
    np.add.at(y, (hr_arr, z_arr), sev)
    np.add.at(n, (hr_arr, z_arr), 1)
    return y, n, len(df)


def process_speeds(polygons) -> tuple[np.ndarray, int]:
    path = os.path.join(RAW_DIR, "nyc_speeds_2021.parquet")
    df = pd.read_parquet(path)
    df["speed"] = pd.to_numeric(df["speed"], errors="coerce")
    df = df[(df["speed"] > 0) & (df["speed"] < 120)].copy()

    # Map unique link_ids to zone indices
    links = df[["link_id", "link_points"]].drop_duplicates(subset=["link_id"])
    tree = STRtree(polygons)
    link_to_zones: Dict[str, List[int]] = {}
    for lid, pts_str in zip(links["link_id"], links["link_points"]):
        if not isinstance(pts_str, str) or not pts_str.strip():
            continue
        coords = []
        for token in pts_str.strip().split():
            parts = token.split(",")
            if len(parts) == 2:
                try:
                    lat, lon = float(parts[0]), float(parts[1])
                    if 40.4 < lat < 41.0 and -74.3 < lon < -73.6:
                        coords.append((lon, lat))
                except ValueError:
                    continue
        if len(coords) >= 2:
            geom = LineString(coords)
            hits = tree.query(geom, predicate="intersects")
            if len(hits) > 0:
                link_to_zones[lid] = [int(h) for h in hits]
        elif len(coords) == 1:
            from shapely.geometry import Point
            hits = tree.query(Point(coords[0]), predicate="intersects")
            if len(hits) > 0:
                link_to_zones[lid] = [int(h) for h in hits]

    # Filter to links intersecting our 67 zones
    df = df[df["link_id"].isin(link_to_zones)].copy()
    n_records = len(df)
    ts = pd.to_datetime(df["data_as_of"], errors="coerce")
    t_start = pd.Timestamp("2021-01-01 00:00:00")
    df["hr"] = ((ts - t_start).dt.total_seconds() // 3600).astype("Int64")
    df = df[df["hr"].notna() & (df["hr"] >= 0) & (df["hr"] < 8760)].copy()
    df["hr"] = df["hr"].astype(np.int64)

    # Explode link_id -> zone_idx
    df["zone_list"] = df["link_id"].map(link_to_zones)
    df_exp = df[["hr", "speed", "zone_list"]].explode("zone_list")
    df_exp["zone_idx"] = df_exp["zone_list"].astype(np.int64)
    grp = df_exp.groupby(["hr", "zone_idx"])["speed"].mean()

    speed_mat = np.full((8760, 67), np.nan, dtype=np.float32)
    for (hr, zid), val in grp.items():
        speed_mat[int(hr), int(zid)] = float(val)

    # Interpolate along time for active zones, then fill inactive zones with hourly city mean
    df_sp = pd.DataFrame(speed_mat)
    df_sp = df_sp.interpolate(method="linear", axis=0, limit_direction="both")
    hourly_mean = df_sp.mean(axis=1).ffill().bfill()
    for col in df_sp.columns:
        if df_sp[col].isna().any():
            df_sp[col] = df_sp[col].fillna(hourly_mean)
    global_mean = float(df_sp.to_numpy().mean())
    speed_mat = df_sp.fillna(global_mean).to_numpy(dtype=np.float32)
    return speed_mat, n_records


def process_weather() -> tuple[np.ndarray, int]:
    path = os.path.join(RAW_DIR, "nyc_weather_jfk_2021.csv")
    df = pd.read_csv(path, na_values=["M", "T", ""])
    n_reports = len(df)
    df["valid"] = pd.to_datetime(df["valid"])
    for col in ["tmpf", "relh", "sknt", "gust", "vsby"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # When gust is missing, approximate with sustained wind speed
    df["gust"] = df["gust"].fillna(df["sknt"])

    df["hr_ts"] = df["valid"].dt.floor("h")
    hourly = df.groupby("hr_ts")[["tmpf", "relh", "sknt", "gust", "vsby"]].mean()
    full_idx = pd.date_range("2021-01-01 00:00:00", periods=8760, freq="h")
    hourly = hourly.reindex(full_idx)
    hourly = hourly.interpolate(method="linear", axis=0, limit_direction="both").ffill().bfill()
    assert len(hourly) == 8760 and not hourly.isna().any().any()
    return hourly.to_numpy(dtype=np.float32), n_reports


def process_roads(polygons) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
    path = os.path.join(RAW_DIR, "nyc_centerline.geojson")
    with open(path, "r") as f:
        gj = json.load(f)

    # Filter bbox around Brooklyn+bordering Queens first for speed
    from shapely.ops import unary_union
    union_poly = unary_union(polygons)
    minx, miny, maxx, maxy = union_poly.bounds

    # Project to EPSG:2263 (US survey feet -> meters -> km) for accurate road lengths
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:2263", always_xy=True)
    ft_to_km = 0.304800609601219 / 1000.0

    # Slight buffer (~15m ~ 0.00015 deg) to detect connecting segments meeting at zone borders
    polys_buf = [p.buffer(0.00015) for p in polygons]
    tree = STRtree(polygons)
    tree_buf = STRtree(polys_buf)

    road_count = np.zeros(67, dtype=np.float32)
    road_length_km = np.zeros(67, dtype=np.float32)
    n_road_conn = np.zeros((67, 67), dtype=np.float32)

    kept_segments = 0
    total_km = 0.0

    for feat in gj["features"]:
        geom_dict = feat.get("geometry")
        if not geom_dict:
            continue
        geom = shape(geom_dict)
        gminx, gminy, gmaxx, gmaxy = geom.bounds
        if gmaxx < minx or gminx > maxx or gmaxy < miny or gminy > maxy:
            continue

        hits = tree.query(geom, predicate="intersects")
        if len(hits) == 0:
            continue

        kept_segments += 1
        # Compute length in km
        if geom.geom_type == "LineString":
            lines = [geom]
        elif geom.geom_type == "MultiLineString":
            lines = list(geom.geoms)
        else:
            lines = []

        seg_len_km = 0.0
        for ln in lines:
            xs, ys = ln.xy
            px, py = transformer.transform(xs, ys)
            seg_len_km += LineString(zip(px, py)).length * ft_to_km
        total_km += seg_len_km

        # Attribute count & proportional length to intersected zones
        for zi in hits:
            road_count[int(zi)] += 1.0
            inter = geom.intersection(polygons[int(zi)])
            if not inter.is_empty and geom.length > 0:
                frac = inter.length / geom.length
                road_length_km[int(zi)] += float(seg_len_km * frac)

        # Connectivity between zones using slightly buffered zone boundaries
        conn_hits = tree_buf.query(geom, predicate="intersects")
        if len(conn_hits) >= 2:
            uniq = sorted(set(int(h) for h in conn_hits))
            for a_i in range(len(uniq)):
                for b_i in range(a_i + 1, len(uniq)):
                    u, v = uniq[a_i], uniq[b_i]
                    n_road_conn[u, v] += 1.0
                    n_road_conn[v, u] += 1.0

    adj, adj_norm = build_road_adjacency_matrix(n_road_conn)
    return road_count, road_length_km, adj, adj_norm, kept_segments, total_km


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    zone_ids, polygons = load_brooklyn_67_zones(os.path.join(REPO_ROOT, "data", "raw", "taxi_zones.zip"))

    print("1/5 Processing accidents...")
    y, n_acc, total_acc = process_accidents(polygons)

    print("2/5 Loading taxi inflow/outflow...")
    taxi_npz = np.load(os.path.join(RAW_DIR, "nyc_taxi_2021_hourly.npz"))
    inflow = taxi_npz["inflow"]
    outflow = taxi_npz["outflow"]
    total_taxi = int(taxi_npz["total_trips"])

    print("3/5 Processing speeds...")
    speed_mat, total_speed = process_speeds(polygons)

    print("4/5 Processing weather...")
    weather_mat, total_weather = process_weather()

    print("5/5 Processing road network & adjacency...")
    road_count, road_length_km, adj, adj_norm, total_roads, total_km = process_roads(polygons)

    # Assemble X: (8760, 67, 10)
    x = np.zeros((8760, 67, 10), dtype=np.float32)
    x[:, :, 0] = inflow
    x[:, :, 1] = outflow
    x[:, :, 2] = speed_mat
    x[:, :, 3:8] = weather_mat[:, None, :]
    x[:, :, 8] = road_count[None, :]
    x[:, :, 9] = road_length_km[None, :]

    ts_idx = pd.date_range("2021-01-01 00:00:00", periods=8760, freq="h")
    tod = ts_idx.hour.to_numpy(dtype=np.int64)
    dow = ts_idx.dayofweek.to_numpy(dtype=np.int64)

    np.savez_compressed(
        OUT_PATH,
        X=x,
        Y=y,
        N=n_acc,
        adj=adj,
        adj_norm=adj_norm,
        tod=tod,
        dow=dow,
        zone_ids=np.array(zone_ids, dtype=np.int64),
    )

    print("\n=== BROOKLYN 2021 DATASET STATISTICS (vs Table I) ===")
    print(f"Regions:          67 (Table I: 67)")
    print(f"Time slots:       8,760")
    print(f"Traffic accidents:{total_acc:,} (Table I: 36,354)")
    print(f"Non-zero Y slots: {(y > 0).sum():,} / {y.size:,} ({100*(y>0).mean():.2f}%)")
    print(f"Taxi records:     {total_taxi:,} (Table I: 7,218k)")
    print(f"Speed records:    {total_speed:,} (Table I: 2,080k)")
    print(f"Weather reports:  {total_weather:,} (Table I: 8,740)")
    print(f"Road segments:    {total_roads:,} (Table I: 28,502)")
    print(f"Road length (km): {total_km:,.1f} (Table I: 10,230 km)")
    print(f"Adj edges (>0):   {int((adj > 0).sum())} / {67*67}")
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()

