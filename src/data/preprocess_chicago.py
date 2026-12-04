"""Preprocess Chicago (2022) raw open data into DualRisk tensors (X, Y, N, A, tod, dow)."""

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
    load_chicago_77_areas,
    map_points_to_regions,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(REPO_ROOT, "data", "raw", "chicago")
OUT_PATH = os.path.join(REPO_ROOT, "data", "processed", "chicago_2022.npz")


def process_accidents(polygons) -> tuple[np.ndarray, np.ndarray, int]:
    path = os.path.join(RAW_DIR, "chicago_crashes_2022.parquet")
    df = pd.read_parquet(path)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "crash_date"]).copy()
    df = df[
        (df["latitude"] > 41.60)
        & (df["latitude"] < 42.10)
        & (df["longitude"] > -88.0)
        & (df["longitude"] < -87.4)
    ].copy()

    zone_idx = map_points_to_regions(
        df["longitude"].to_numpy(), df["latitude"].to_numpy(), polygons
    )
    df["zone_idx"] = zone_idx
    df = df[df["zone_idx"] >= 0].copy()

    ts = pd.to_datetime(df["crash_date"], errors="coerce")
    t_start = pd.Timestamp("2022-01-01 00:00:00")
    hr = ((ts - t_start).dt.total_seconds() // 3600).astype("Int64")
    valid = hr.notna() & (hr >= 0) & (hr < 8760)
    df = df[valid].copy()

    hr_arr = hr[valid].to_numpy(dtype=np.int64)
    z_arr = df["zone_idx"].to_numpy(dtype=np.int64)

    fatal = pd.to_numeric(df["injuries_fatal"], errors="coerce").fillna(0).to_numpy()
    injured = pd.to_numeric(df["injuries_total"], errors="coerce").fillna(0).to_numpy()
    sev = np.ones(len(df), dtype=np.float32)
    sev[injured > 0] = 2.0
    sev[fatal > 0] = 3.0

    y = np.zeros((8760, 77), dtype=np.float32)
    n = np.zeros((8760, 77), dtype=np.int32)
    np.add.at(y, (hr_arr, z_arr), sev)
    np.add.at(n, (hr_arr, z_arr), 1)
    return y, n, len(df)


def process_speeds(polygons) -> tuple[np.ndarray, int]:
    meta = pd.read_csv(os.path.join(RAW_DIR, "chicago_speed_segments.csv"))
    tree = STRtree(polygons)
    seg_to_zones: Dict[int, List[int]] = {}
    for _, row in meta.iterrows():
        try:
            slon, slat = float(row["start_longitude"]), float(row["start_latitude"])
            elon, elat = float(row["end_longitude"]), float(row["end_latitude"])
            sid = int(row["segment_id"])
        except (ValueError, TypeError):
            continue
        geom = LineString([(slon, slat), (elon, elat)])
        hits = tree.query(geom, predicate="intersects")
        if len(hits) > 0:
            seg_to_zones[sid] = [int(h) for h in hits]

    df = pd.read_parquet(os.path.join(RAW_DIR, "chicago_speeds_2022_hourly.parquet"))
    total_raw_records = int(df.drop_duplicates(subset=["day_idx"])["raw_rows"].sum()) if "raw_rows" in df.columns else len(df)
    df = df[df["segment_id"].isin(seg_to_zones)].copy()
    df["global_hr"] = df["day_idx"].astype(np.int64) * 24 + df["hr"].astype(np.int64)
    df = df[(df["global_hr"] >= 0) & (df["global_hr"] < 8760)].copy()

    df["zone_list"] = df["segment_id"].map(seg_to_zones)
    df_exp = df[["global_hr", "speed_sum", "speed_cnt", "zone_list"]].explode("zone_list")
    df_exp["zone_idx"] = df_exp["zone_list"].astype(np.int64)
    grp = df_exp.groupby(["global_hr", "zone_idx"], as_index=False).agg(
        s_sum=("speed_sum", "sum"), s_cnt=("speed_cnt", "sum")
    )
    grp["avg_spd"] = grp["s_sum"] / np.maximum(grp["s_cnt"], 1.0)

    speed_mat = np.full((8760, 77), np.nan, dtype=np.float32)
    speed_mat[grp["global_hr"].to_numpy(dtype=np.int64), grp["zone_idx"].to_numpy(dtype=np.int64)] = grp["avg_spd"].to_numpy(dtype=np.float32)

    df_sp = pd.DataFrame(speed_mat)
    df_sp = df_sp.interpolate(method="linear", axis=0, limit_direction="both")
    hourly_mean = df_sp.mean(axis=1).ffill().bfill()
    for col in df_sp.columns:
        if df_sp[col].isna().any():
            df_sp[col] = df_sp[col].fillna(hourly_mean)
    global_mean = float(df_sp.to_numpy().mean())
    speed_mat = df_sp.fillna(global_mean).to_numpy(dtype=np.float32)
    return speed_mat, total_raw_records


def process_weather() -> tuple[np.ndarray, int]:
    path = os.path.join(RAW_DIR, "chicago_weather_ord_2022.csv")
    df = pd.read_csv(path, na_values=["M", "T", ""])
    n_reports = len(df)
    df["valid"] = pd.to_datetime(df["valid"])
    for col in ["tmpf", "relh", "sknt", "gust", "vsby"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["gust"] = df["gust"].fillna(df["sknt"])

    df["hr_ts"] = df["valid"].dt.floor("h")
    hourly = df.groupby("hr_ts")[["tmpf", "relh", "sknt", "gust", "vsby"]].mean()
    full_idx = pd.date_range("2022-01-01 00:00:00", periods=8760, freq="h")
    hourly = hourly.reindex(full_idx)
    hourly = hourly.interpolate(method="linear", axis=0, limit_direction="both").ffill().bfill()
    assert len(hourly) == 8760 and not hourly.isna().any().any()
    return hourly.to_numpy(dtype=np.float32), n_reports


def process_roads(polygons) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
    path = os.path.join(RAW_DIR, "chicago_roads.geojson")
    with open(path, "r") as f:
        gj = json.load(f)

    # Project WGS84 -> EPSG:26916 (NAD83 UTM Zone 16N, meters -> km) for exact Chicago lengths
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:26916", always_xy=True)

    polys_buf = [p.buffer(0.00015) for p in polygons]
    tree = STRtree(polygons)
    tree_buf = STRtree(polys_buf)

    road_count = np.zeros(77, dtype=np.float32)
    road_length_km = np.zeros(77, dtype=np.float32)
    n_road_conn = np.zeros((77, 77), dtype=np.float32)

    kept_segments = 0
    total_km = 0.0

    for feat in gj["features"]:
        geom_dict = feat.get("geometry")
        if not geom_dict:
            continue
        geom = shape(geom_dict)
        hits = tree.query(geom, predicate="intersects")
        if len(hits) == 0:
            continue

        kept_segments += 1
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
            seg_len_km += LineString(zip(px, py)).length / 1000.0
        total_km += seg_len_km

        for zi in hits:
            road_count[int(zi)] += 1.0
            inter = geom.intersection(polygons[int(zi)])
            if not inter.is_empty and geom.length > 0:
                frac = inter.length / geom.length
                road_length_km[int(zi)] += float(seg_len_km * frac)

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
    area_ids, polygons = load_chicago_77_areas(
        os.path.join(RAW_DIR, "chicago_community_areas.geojson")
    )

    print("1/5 Processing accidents...")
    y, n_acc, total_acc = process_accidents(polygons)

    print("2/5 Loading taxi inflow/outflow...")
    taxi_npz = np.load(os.path.join(RAW_DIR, "chicago_taxi_2022_hourly.npz"))
    inflow = taxi_npz["inflow"]
    outflow = taxi_npz["outflow"]
    total_taxi = int(taxi_npz["total_trips"])

    print("3/5 Processing speeds...")
    speed_mat, total_speed = process_speeds(polygons)

    print("4/5 Processing weather...")
    weather_mat, total_weather = process_weather()

    print("5/5 Processing road network & adjacency...")
    road_count, road_length_km, adj, adj_norm, total_roads, total_km = process_roads(polygons)

    x = np.zeros((8760, 77, 10), dtype=np.float32)
    x[:, :, 0] = inflow
    x[:, :, 1] = outflow
    x[:, :, 2] = speed_mat
    x[:, :, 3:8] = weather_mat[:, None, :]
    x[:, :, 8] = road_count[None, :]
    x[:, :, 9] = road_length_km[None, :]

    ts_idx = pd.date_range("2022-01-01 00:00:00", periods=8760, freq="h")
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
        zone_ids=np.array(area_ids, dtype=np.int64),
    )

    print("\n=== CHICAGO 2022 DATASET STATISTICS (vs Table I) ===")
    print(f"Regions:          77 (Table I: 77)")
    print(f"Time slots:       8,760")
    print(f"Traffic accidents:{total_acc:,} (Table I: 107,151)")
    print(f"Non-zero Y slots: {(y > 0).sum():,} / {y.size:,} ({100*(y>0).mean():.2f}%)")
    print(f"Taxi records:     {total_taxi:,} (Table I: 5,471k)")
    print(f"Speed records:    {total_speed:,} (Table I: 1,282k)")
    print(f"Weather reports:  {total_weather:,} (Table I: 8,779)")
    print(f"Road segments:    {total_roads:,} (Table I: 16,065)")
    print(f"Road length (km): {total_km:,.1f} (Table I: 6,205 km)")
    print(f"Adj edges (>0):   {int((adj > 0).sum())} / {77*77}")
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()

