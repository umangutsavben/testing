"""Download and cache raw Chicago (2022) datasets from Chicago Open Data, GitHub, and IEM METAR."""

import concurrent.futures
import io
import json
import os
import random
import subprocess
import time
import urllib.parse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW_DIR = os.path.join(REPO_ROOT, "data", "raw", "chicago")


def curl_download(url: str, out_path: str = None, timeout: int = 90, retries: int = 10) -> bytes:
    """Download URL via /usr/bin/curl with jittered exponential backoff for Socrata 503s."""
    for attempt in range(retries):
        cmd = ["/usr/bin/curl", "-sSL", "--max-time", str(timeout)]
        if out_path:
            tmp = out_path + ".part"
            res = subprocess.run(cmd + ["-o", tmp, url], capture_output=True)
            if res.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0:
                with open(tmp, "rb") as f:
                    head = f.read(200)
                if b'"errorCode":"service-unavailable"' not in head and b'"error":true' not in head:
                    os.replace(tmp, out_path)
                    return b""
        else:
            res = subprocess.run(cmd + [url], capture_output=True)
            if res.returncode == 0 and len(res.stdout) > 0:
                head = res.stdout[:200]
                if b'"errorCode":"service-unavailable"' not in head and b'"error":true' not in head:
                    return res.stdout
        time.sleep(min(30.0, (1.8 ** attempt) + random.uniform(0.5, 1.5)))
    raise RuntimeError(f"Failed after {retries} attempts: {url}")


def download_community_areas() -> str:
    out_path = os.path.join(RAW_DIR, "chicago_community_areas.geojson")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100_000:
        print(f"[areas] Cached: {out_path}")
        return out_path
    print("[areas] Downloading 77 Chicago Community Areas GeoJSON...")
    curl_download("https://data.cityofchicago.org/resource/igwz-8jzy.geojson", out_path=out_path)
    print(f"[areas] Saved -> {out_path}")
    return out_path


def download_weather_2022() -> str:
    out_path = os.path.join(RAW_DIR, "chicago_weather_ord_2022.csv")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100_000:
        print(f"[weather] Cached: {out_path}")
        return out_path
    print("[weather] Downloading METAR weather (ORD 2022)...")
    url = (
        "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
        "?station=ORD&data=tmpf&data=relh&data=sknt&data=gust&data=vsby"
        "&year1=2022&month1=1&day1=1&year2=2023&month2=1&day2=1"
        "&tz=America%2FChicago&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no"
    )
    curl_download(url, out_path=out_path)
    print(f"[weather] Saved -> {out_path}")
    return out_path


def download_roads_2022() -> str:
    out_path = os.path.join(RAW_DIR, "chicago_roads.geojson")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 10_000_000:
        print(f"[roads] Cached: {out_path}")
        return out_path
    print("[roads] Downloading Chicago Street Centerlines (87MB)...")
    url = "https://raw.githubusercontent.com/Chicago/osd-street-center-line/master/data/Transportation.geojson"
    curl_download(url, out_path=out_path, timeout=240)
    print(f"[roads] Saved -> {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB)")
    return out_path


def _fetch_crash_week(args):
    idx, start_dt, end_dt = args
    p = os.path.join(RAW_DIR, "crash_chunks", f"week_{idx:02d}.json")
    if os.path.exists(p) and os.path.getsize(p) > 2:
        return p
    where = urllib.parse.quote(
        f"crash_date >= '{start_dt.strftime('%Y-%m-%dT%H:%M:%S')}' AND "
        f"crash_date < '{end_dt.strftime('%Y-%m-%dT%H:%M:%S')}'"
    )
    url = (
        f"https://data.cityofchicago.org/resource/85ca-t3if.json"
        f"?$select=crash_date,latitude,longitude,injuries_total,injuries_fatal"
        f"&$where={where}&$limit=50000"
    )
    raw = curl_download(url, timeout=60, retries=8)
    with open(p, "wb") as f:
        f.write(raw)
    return p


def download_crashes_2022() -> str:
    out_path = os.path.join(RAW_DIR, "chicago_crashes_2022.parquet")
    if os.path.exists(out_path):
        print(f"[crashes] Cached: {out_path}")
        return out_path

    os.makedirs(os.path.join(RAW_DIR, "crash_chunks"), exist_ok=True)
    print("[crashes] Downloading Chicago Traffic Crashes (2022)...")
    chunks = []
    cur = datetime(2022, 1, 1)
    end = datetime(2023, 1, 1)
    idx = 0
    while cur < end:
        nxt = min(cur + timedelta(days=7), end)
        chunks.append((idx, cur, nxt))
        cur = nxt
        idx += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        paths = list(ex.map(_fetch_crash_week, chunks))

    rows = []
    for p in paths:
        with open(p, "r") as f:
            rows.extend(json.load(f))
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    print(f"[crashes] Saved {len(df):,} Chicago 2022 crashes -> {out_path}")
    return out_path


def _fetch_taxi_day(day_idx: int):
    day_dt = datetime(2022, 1, 1) + timedelta(days=day_idx)
    p = os.path.join(RAW_DIR, "taxi_days", f"day_{day_idx:03d}.npz")
    if os.path.exists(p):
        d = np.load(p)
        return d["inflow"], d["outflow"], int(d["total"])

    inflow = np.zeros((24, 77), dtype=np.float32)
    outflow = np.zeros((24, 77), dtype=np.float32)
    total_cnt = 0

    # Query in 6-hour sub-windows for reliability and <5s response per call
    for h_start in (0, 6, 12, 18):
        s_dt = day_dt + timedelta(hours=h_start)
        e_dt = s_dt + timedelta(hours=6)
        where = urllib.parse.quote(
            f"trip_start_timestamp >= '{s_dt.strftime('%Y-%m-%dT%H:%M:%S')}' AND "
            f"trip_start_timestamp < '{e_dt.strftime('%Y-%m-%dT%H:%M:%S')}'"
        )
        offset = 0
        limit = 50000
        while True:
            url = (
                f"https://data.cityofchicago.org/resource/wrvz-psew.csv"
                f"?$select=trip_start_timestamp,trip_end_timestamp,pickup_community_area,dropoff_community_area"
                f"&$where={where}&$limit={limit}&$offset={offset}"
            )
            raw = curl_download(url, timeout=45, retries=8)
            df = pd.read_csv(io.BytesIO(raw))
            if len(df) == 0:
                break
            total_cnt += len(df)

            pu_ts = pd.to_datetime(df["trip_start_timestamp"], errors="coerce")
            pu_ca = pd.to_numeric(df["pickup_community_area"], errors="coerce")
            m_pu = pu_ts.notna() & pu_ca.notna() & (pu_ca >= 1) & (pu_ca <= 77)
            if m_pu.any():
                hrs = pu_ts[m_pu].dt.hour.to_numpy(dtype=np.int64)
                cas = pu_ca[m_pu].to_numpy(dtype=np.int64) - 1
                np.add.at(outflow, (hrs, cas), 1.0)

            do_ts = pd.to_datetime(df["trip_end_timestamp"], errors="coerce")
            do_ca = pd.to_numeric(df["dropoff_community_area"], errors="coerce")
            # Attribute dropoff to hour within day_dt if same day (else approximate by trip_start hour)
            do_hr = ((do_ts - pd.Timestamp(day_dt)).dt.total_seconds() // 3600)
            m_do = do_ts.notna() & do_ca.notna() & (do_ca >= 1) & (do_ca <= 77) & (do_hr >= 0) & (do_hr < 24)
            if m_do.any():
                hrs = do_hr[m_do].to_numpy(dtype=np.int64)
                cas = do_ca[m_do].to_numpy(dtype=np.int64) - 1
                np.add.at(inflow, (hrs, cas), 1.0)

            if len(df) < limit:
                break
            offset += limit

    np.savez_compressed(p, inflow=inflow, outflow=outflow, total=np.int64(total_cnt))
    if day_idx % 30 == 0 or day_idx == 364:
        print(f"  [taxi] day {day_idx+1}/365 done ({total_cnt:,} trips)")
    return inflow, outflow, total_cnt


def download_taxi_2022() -> str:
    out_path = os.path.join(RAW_DIR, "chicago_taxi_2022_hourly.npz")
    if os.path.exists(out_path):
        print(f"[taxi] Cached: {out_path}")
        return out_path

    os.makedirs(os.path.join(RAW_DIR, "taxi_days"), exist_ok=True)
    print("[taxi] Downloading & aggregating Chicago Taxi Trips (2022)...")
    inflow = np.zeros((8760, 77), dtype=np.float32)
    outflow = np.zeros((8760, 77), dtype=np.float32)
    total_trips = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for d_idx, (inf, outf, cnt) in enumerate(ex.map(_fetch_taxi_day, range(365))):
            inflow[d_idx * 24 : (d_idx + 1) * 24] = inf
            outflow[d_idx * 24 : (d_idx + 1) * 24] = outf
            total_trips += cnt

    np.savez_compressed(out_path, inflow=inflow, outflow=outflow, total_trips=np.int64(total_trips))
    print(f"[taxi] Saved {total_trips:,} Chicago 2022 taxi trips -> {out_path}")
    return out_path


def download_speed_segments_meta() -> str:
    out_path = os.path.join(RAW_DIR, "chicago_speed_segments.csv")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 10_000:
        print(f"[speed_meta] Cached: {out_path}")
        return out_path
    print("[speed_meta] Fetching Chicago Traffic Tracker segment coordinates...")
    where = urllib.parse.quote(
        "time >= '2022-05-13T12:00:00' AND time < '2022-05-13T14:00:00'"
    )
    url = (
        f"https://data.cityofchicago.org/resource/sxs8-h27x.csv"
        f"?$select=segment_id,start_latitude,start_longitude,end_latitude,end_longitude"
        f"&$where={where}&$limit=50000"
    )
    raw = curl_download(url, timeout=60, retries=8)
    df = pd.read_csv(io.BytesIO(raw)).drop_duplicates(subset=["segment_id"])
    df.to_csv(out_path, index=False)
    print(f"[speed_meta] Saved {len(df)} unique speed segments -> {out_path}")
    return out_path


def _fetch_speed_day(day_idx: int):
    day_dt = datetime(2022, 1, 1) + timedelta(days=day_idx)
    p = os.path.join(RAW_DIR, "speed_days", f"day_{day_idx:03d}.parquet")
    if os.path.exists(p):
        return p

    dfs = []
    total_rows = 0
    for h_start in (0, 12):
        s_dt = day_dt + timedelta(hours=h_start)
        e_dt = s_dt + timedelta(hours=12)
        where = urllib.parse.quote(
            f"time >= '{s_dt.strftime('%Y-%m-%dT%H:%M:%S')}' AND "
            f"time < '{e_dt.strftime('%Y-%m-%dT%H:%M:%S')}' AND speed > 0"
        )
        url = (
            f"https://data.cityofchicago.org/resource/sxs8-h27x.csv"
            f"?$select=time,segment_id,speed&$where={where}&$limit=50000"
        )
        raw = curl_download(url, timeout=60, retries=8)
        df = pd.read_csv(io.BytesIO(raw))
        if len(df) > 0:
            # Aggregate hourly per segment immediately so storage stays tiny
            df["hr"] = pd.to_datetime(df["time"]).dt.hour
            agg = df.groupby(["hr", "segment_id"], as_index=False).agg(
                speed_sum=("speed", "sum"),
                speed_cnt=("speed", "count"),
            )
            dfs.append(agg)
            total_rows += len(df)

    out_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=["hr", "segment_id", "speed_sum", "speed_cnt"])
    out_df["day_idx"] = day_idx
    out_df["raw_rows"] = total_rows
    out_df.to_parquet(p, index=False)
    if day_idx % 30 == 0 or day_idx == 364:
        print(f"  [speeds] day {day_idx+1}/365 done ({total_rows:,} speed records)")
    return p


def download_speeds_2022() -> str:
    out_path = os.path.join(RAW_DIR, "chicago_speeds_2022_hourly.parquet")
    if os.path.exists(out_path):
        print(f"[speeds] Cached: {out_path}")
        return out_path

    os.makedirs(os.path.join(RAW_DIR, "speed_days"), exist_ok=True)
    print("[speeds] Downloading & hourly-aggregating Chicago Traffic Tracker (2022)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        paths = list(ex.map(_fetch_speed_day, range(365)))

    dfs = [pd.read_parquet(p) for p in paths]
    full_df = pd.concat(dfs, ignore_index=True)
    full_df.to_parquet(out_path, index=False)
    print(f"[speeds] Saved hourly speed aggregates -> {out_path}")
    return out_path


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    download_community_areas()
    download_weather_2022()
    download_roads_2022()
    download_crashes_2022()
    download_speed_segments_meta()
    download_taxi_2022()
    download_speeds_2022()
    print("[done] All Chicago 2022 raw files downloaded!")


if __name__ == "__main__":
    main()

