"""Download and cache raw Brooklyn (2021) datasets from NYC Open Data, TLC, and IEM METAR."""

import concurrent.futures
import io
import os
import subprocess
import time
import urllib.parse
from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd

from src.data.geo_utils import load_brooklyn_67_zones

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(REPO_ROOT, "data", "raw", "brooklyn")


def curl_download(url: str, out_path: str = None, timeout: int = 120, retries: int = 4) -> bytes:
    """Download URL using system /usr/bin/curl with retries."""
    for attempt in range(retries):
        cmd = ["/usr/bin/curl", "-sSL", "--max-time", str(timeout)]
        if out_path:
            tmp = out_path + ".part"
            res = subprocess.run(cmd + ["-o", tmp, url], capture_output=True)
            if res.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
                os.replace(tmp, out_path)
                return b""
        else:
            res = subprocess.run(cmd + [url], capture_output=True)
            if res.returncode == 0 and len(res.stdout) > 0:
                # Check not Socrata service-unavailable JSON error
                head = res.stdout[:200]
                if b'"errorCode":"service-unavailable"' not in head and b'"error":true' not in head:
                    return res.stdout
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download after {retries} attempts: {url}")


def download_crashes_2021() -> str:
    out_path = os.path.join(RAW_DIR, "nyc_crashes_2021.csv")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1_000_000:
        print(f"[crashes] Cached: {out_path}")
        return out_path

    print("[crashes] Downloading NYC Motor Vehicle Collisions (2021)...")
    dfs = []
    offset = 0
    limit = 50000
    cols = (
        "crash_date,crash_time,borough,latitude,longitude,"
        "number_of_persons_injured,number_of_persons_killed"
    )
    where = urllib.parse.quote(
        "crash_date >= '2021-01-01T00:00:00' AND crash_date < '2022-01-01T00:00:00'"
    )
    while True:
        url = (
            f"https://data.cityofnewyork.us/resource/h9gi-nx95.csv"
            f"?$select={cols}&$where={where}&$order=:id&$limit={limit}&$offset={offset}"
        )
        raw = curl_download(url, timeout=90)
        df = pd.read_csv(io.BytesIO(raw))
        if len(df) == 0:
            break
        dfs.append(df)
        print(f"  fetched {len(df)} rows (offset={offset})")
        if len(df) < limit:
            break
        offset += limit

    full_df = pd.concat(dfs, ignore_index=True)
    full_df.to_csv(out_path, index=False)
    print(f"[crashes] Saved {len(full_df)} total NYC 2021 crashes -> {out_path}")
    return out_path


def download_weather_2021() -> str:
    out_path = os.path.join(RAW_DIR, "nyc_weather_jfk_2021.csv")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100_000:
        print(f"[weather] Cached: {out_path}")
        return out_path

    print("[weather] Downloading METAR weather (JFK + LGA 2021)...")
    url_jfk = (
        "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
        "?station=JFK&data=tmpf&data=relh&data=sknt&data=gust&data=vsby"
        "&year1=2021&month1=1&day1=1&year2=2022&month2=1&day2=1"
        "&tz=America%2FNew_York&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no"
    )
    raw = curl_download(url_jfk, timeout=60)
    with open(out_path, "wb") as f:
        f.write(raw)
    print(f"[weather] Saved -> {out_path}")
    return out_path


def download_centerlines() -> str:
    out_path = os.path.join(RAW_DIR, "nyc_centerline.geojson")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 5_000_000:
        print(f"[roads] Cached: {out_path}")
        return out_path

    print("[roads] Downloading NYC Street Centerline (Brooklyn + Queens)...")
    import json as _json
    features = []
    offset = 0
    limit = 20000
    where = urllib.parse.quote("boroughcode='3' OR boroughcode='4'")
    while True:
        url = (
            f"https://data.cityofnewyork.us/resource/inkn-q76z.geojson"
            f"?$select=the_geom,boroughcode&$where={where}&$order=:id&$limit={limit}&$offset={offset}"
        )
        raw = curl_download(url, timeout=120, retries=5)
        gj = _json.loads(raw)
        feats = gj.get("features", [])
        if not feats:
            break
        features.extend(feats)
        print(f"  fetched {len(feats)} road segments (offset={offset})")
        if len(feats) < limit:
            break
        offset += limit

    with open(out_path, "w") as f:
        _json.dump({"type": "FeatureCollection", "features": features}, f)
    print(f"[roads] Saved {len(features)} segments -> {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)")
    return out_path


def _process_tlc_month(args):
    month, zone_to_idx = args
    t_start = pd.Timestamp("2021-01-01 00:00:00")
    inflow = np.zeros((8760, 67), dtype=np.float32)
    outflow = np.zeros((8760, 67), dtype=np.float32)
    total_bk_trips = 0

    tmp_dir = os.path.join(RAW_DIR, "tlc_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    bk_set = set(zone_to_idx.keys())

    specs = [
        ("yellow", f"https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2021-{month:02d}.parquet",
         "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID"),
        ("green", f"https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_2021-{month:02d}.parquet",
         "lpep_pickup_datetime", "lpep_dropoff_datetime", "PULocationID", "DOLocationID"),
        ("fhv", f"https://d37ci6vzurychx.cloudfront.net/trip-data/fhv_tripdata_2021-{month:02d}.parquet",
         "pickup_datetime", "dropOff_datetime", "PUlocationID", "DOlocationID"),
    ]

    for kind, url, pu_col, do_col, pu_loc, do_loc in specs:
        pq_path = os.path.join(tmp_dir, f"{kind}_2021_{month:02d}.parquet")
        if not os.path.exists(pq_path):
            curl_download(url, out_path=pq_path, timeout=180)
        df = pd.read_parquet(pq_path, columns=[pu_col, do_col, pu_loc, do_loc])
        # Count records touching bk67
        pu_valid = df[pu_loc].isin(bk_set)
        do_valid = df[do_loc].isin(bk_set)
        total_bk_trips += int((pu_valid | do_valid).sum())

        # Outflow = pickups in bk67 at pickup hour
        df_pu = df.loc[pu_valid, [pu_col, pu_loc]].copy()
        hr_pu = ((pd.to_datetime(df_pu[pu_col]) - t_start).dt.total_seconds() // 3600).astype(np.int64)
        mask_pu = (hr_pu >= 0) & (hr_pu < 8760)
        hr_pu = hr_pu[mask_pu].to_numpy()
        z_pu = df_pu[pu_loc].iloc[mask_pu.to_numpy()].map(zone_to_idx).to_numpy(dtype=np.int64)
        np.add.at(outflow, (hr_pu, z_pu), 1.0)

        # Inflow = dropoffs in bk67 at dropoff hour
        df_do = df.loc[do_valid, [do_col, do_loc]].copy()
        hr_do = ((pd.to_datetime(df_do[do_col]) - t_start).dt.total_seconds() // 3600).astype(np.int64)
        mask_do = (hr_do >= 0) & (hr_do < 8760)
        hr_do = hr_do[mask_do].to_numpy()
        z_do = df_do[do_loc].iloc[mask_do.to_numpy()].map(zone_to_idx).to_numpy(dtype=np.int64)
        np.add.at(inflow, (hr_do, z_do), 1.0)

        # Remove raw parquet after aggregation to keep workspace clean
        os.remove(pq_path)

    print(f"  [taxi] Month {month:02d}/2021 done: {total_bk_trips:,} bk67 trips")
    return inflow, outflow, total_bk_trips


def download_taxi_2021(zone_ids: List[int]) -> str:
    out_path = os.path.join(RAW_DIR, "nyc_taxi_2021_hourly.npz")
    if os.path.exists(out_path):
        print(f"[taxi] Cached: {out_path}")
        return out_path

    print("[taxi] Downloading & aggregating 2021 Yellow+Green+FHV TLC data...")
    zone_to_idx = {zid: i for i, zid in enumerate(zone_ids)}
    inflow = np.zeros((8760, 67), dtype=np.float32)
    outflow = np.zeros((8760, 67), dtype=np.float32)
    total_trips = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for inf, outf, cnt in ex.map(_process_tlc_month, [(m, zone_to_idx) for m in range(1, 13)]):
            inflow += inf
            outflow += outf
            total_trips += cnt

    np.savez_compressed(out_path, inflow=inflow, outflow=outflow, total_trips=np.int64(total_trips))
    print(f"[taxi] Saved hourly taxi flows ({total_trips:,} total bk67 trips) -> {out_path}")
    return out_path


def _fetch_speed_chunk(args):
    idx, start_dt, end_dt = args
    chunk_path = os.path.join(RAW_DIR, "speed_chunks", f"chunk_{idx:03d}.parquet")
    if os.path.exists(chunk_path) and os.path.getsize(chunk_path) > 0:
        return chunk_path

    where = urllib.parse.quote(
        f"(borough='Brooklyn' OR borough='Queens') AND "
        f"data_as_of >= '{start_dt.strftime('%Y-%m-%dT%H:%M:%S')}' AND "
        f"data_as_of < '{end_dt.strftime('%Y-%m-%dT%H:%M:%S')}'"
    )
    dfs = []
    offset = 0
    limit = 50000
    while True:
        url = (
            f"https://data.cityofnewyork.us/resource/i4gi-tjb9.csv"
            f"?$select=data_as_of,speed,link_id,link_points,borough"
            f"&$where={where}&$order=:id&$limit={limit}&$offset={offset}"
        )
        raw = curl_download(url, timeout=90, retries=5)
        df = pd.read_csv(io.BytesIO(raw))
        if len(df) == 0:
            break
        dfs.append(df)
        if len(df) < limit:
            break
        offset += limit

    full_chunk = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    full_chunk.to_parquet(chunk_path, index=False)
    return chunk_path


def download_speeds_2021() -> str:
    out_path = os.path.join(RAW_DIR, "nyc_speeds_2021.parquet")
    if os.path.exists(out_path):
        print(f"[speeds] Cached: {out_path}")
        return out_path

    os.makedirs(os.path.join(RAW_DIR, "speed_chunks"), exist_ok=True)
    print("[speeds] Downloading 2021 NYC DOT Traffic Speeds (Brooklyn+Queens)...")
    chunks = []
    cur = datetime(2021, 1, 1)
    end = datetime(2022, 1, 1)
    idx = 0
    while cur < end:
        nxt = min(cur + timedelta(days=5), end)
        chunks.append((idx, cur, nxt))
        cur = nxt
        idx += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        paths = list(ex.map(_fetch_speed_chunk, chunks))

    dfs = []
    for p in paths:
        df = pd.read_parquet(p)
        if len(df) > 0:
            dfs.append(df)
    full_df = pd.concat(dfs, ignore_index=True)
    full_df.to_parquet(out_path, index=False)
    print(f"[speeds] Saved {len(full_df):,} speed records -> {out_path}")
    return out_path


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    zone_ids, _ = load_brooklyn_67_zones(os.path.join(REPO_ROOT, "data", "raw", "taxi_zones.zip"))
    download_crashes_2021()
    download_weather_2021()
    download_centerlines()
    download_taxi_2021(zone_ids)
    download_speeds_2021()
    print("[done] All Brooklyn 2021 raw files downloaded!")


if __name__ == "__main__":
    main()
