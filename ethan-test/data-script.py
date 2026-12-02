"""
Final Project Pipeline: Is it Hot in Here?
Collects, preprocesses, aligns to a 250 m equal-area grid, and visualizes all 6 layers
specified in the Final Project Proposal:
  1. Surface Heat (Landsat 8/9 C2 L2 via Microsoft Planetary Computer)
  2. Greenness / NDVI (same Landsat scenes)
  3. 3D Buildings (GlobalBuildingAtlas LoD1 footprints + heights)
  4. Terrain (Copernicus DEM GLO-30 via Planetary Computer)
  5. Wind (Global Wind Atlas 10 m mean speed + scene-date overpass wind control)
  6. People (US Census ACS + TIGER for US cities; WorldPop 100 m for non-US cities like London)

Configured to run on London by default.
"""

import os
import re
import time
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
import shapely
from shapely.geometry import box, mapping
from pyproj import Transformer
import requests

import pystac_client
import planetary_computer as pc

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import folium
from folium.raster_layers import ImageOverlay

warnings.filterwarnings("ignore")

# ==============================================================================
# 0. CONFIGURATION & CITY REGISTRY
# ==============================================================================
CITIES = {
    "london": dict(
        name="London",
        country="GBR",
        is_us=False,
        # Greater London bounding box (lon_min, lat_min, lon_max, lat_max)
        bbox=(-0.5104, 51.2868, 0.3340, 51.6919),
        eq_crs="EPSG:27700",          # British National Grid (metric, low distortion for UK)
        summer_months=(6, 7, 8),      # Jun-Aug
        years=(2021, 2022, 2023, 2024),
        gba_continent="europe",
        gba_tiles=["w005_n55_e000_n50", "e000_n55_e005_n50"],  # London straddles 0 deg meridian
        osm_query="Greater London, England, United Kingdom",
        worldpop_url=(
            "https://data.worldpop.org/GIS/Population/Global_2000_2020_Constrained/"
            "2020/BSGM/GBR/gbr_ppp_2020_UNadj_constrained.tif"
        ),
        gwa_wind_url="https://globalwindatlas.info/api/gis/country/GBR/wind-speed/10",
    ),
    "chicago": dict(
        name="Chicago",
        country="USA",
        is_us=True,
        bbox=(-87.95, 41.64, -87.50, 42.03),
        eq_crs="EPSG:5070",
        summer_months=(6, 7, 8),
        years=(2020, 2021, 2022, 2023, 2024),
        state="17",
        place="Chicago",
        gba_continent="northamerica",
        gba_tiles=["w090_n45_w085_n40"],
        gwa_wind_url="https://globalwindatlas.info/api/gis/country/USA/wind-speed/10",
    ),
    "houston": dict(
        name="Houston",
        country="USA",
        is_us=True,
        bbox=(-95.82, 29.52, -95.01, 30.11),
        eq_crs="EPSG:5070",
        summer_months=(6, 7, 8),
        years=(2020, 2021, 2022, 2023, 2024),
        state="48",
        place="Houston",
        gba_continent="northamerica",
        gba_tiles=["w100_n30_w095_n25"],
        gwa_wind_url="https://globalwindatlas.info/api/gis/country/USA/wind-speed/10",
    ),
}

CITY = "london"
CELL = 250           # 250 m grid square size
MIN_PIXELS = 25      # minimum valid 30 m Landsat pixels per 250 m cell
TALL_M = 15.0        # "tall" building threshold in metres (~5 floors)
MAX_CLOUD_COVER = 15 # % scene cloud cover threshold for Landsat
MAX_SCENES = 10      # cap clear summer scenes to keep runtime manageable
TIGER_YEAR = 2023

cfg = CITIES[CITY]
EQ = cfg["eq_crs"]

DATA = Path(os.environ.get("DATA_ROOT", "data")) / CITY
GBA = Path(os.environ.get("GBA_DIR", Path.home() / "gba_data" / CITY))
PROC = DATA / "processed"
CHARTS = PROC / "charts"
for d in (DATA, GBA, PROC, CHARTS):
    d.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# HELPER UTILITIES
# ==============================================================================
def download_file(url: str, dest: Path, timeout: int = 300) -> Path:
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    headers = {"User-Agent": "CS5830-UrbanHeat-Project/1.0"}
    with requests.get(url, stream=True, timeout=timeout, headers=headers) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
    return dest


def get_color_bounds(series: pd.Series, col: str, default_bounds=None):
    """Returns symmetric bounds for LST anomaly and 2nd-98th percentile bounds otherwise."""
    if col == "lst_anom_c":
        return (-6.0, 6.0)
    valid = series.dropna()
    if len(valid) == 0:
        return default_bounds or (0.0, 1.0)
    lo, hi = np.nanpercentile(valid, [2, 98])
    if lo == hi:
        return (float(lo) - 1.0, float(hi) + 1.0)
    return (float(lo), float(hi))


# ==============================================================================
# 1. STUDY AREA BOUNDARY & 250 M GRID
# ==============================================================================
def build_study_area_and_grid():
    print("\n=== 1. Study Area & 250 m Grid ===")
    to_eq = Transformer.from_crs("EPSG:4326", EQ, always_xy=True)
    city_poly = None
    boundary_source = "bounding box (fallback)"

    if cfg["is_us"]:
        try:
            z = None
            for y in range(TIGER_YEAR, TIGER_YEAR - 4, -1):
                try:
                    z = download_file(
                        f"https://www2.census.gov/geo/tiger/TIGER{y}/PLACE/tl_{y}_{cfg['state']}_place.zip",
                        DATA / "census" / f"places_{cfg['state']}_{y}.zip",
                    )
                    break
                except Exception:
                    continue
            pl = gpd.read_file(z)
            pl = pl[pl["NAME"] == cfg["place"]].to_crs(EQ)
            pl = pl.loc[[pl.area.idxmax()]]
            city_poly = pl.geometry.iloc[0]
            boundary_source = f"US Census place boundary for {cfg['place']}"
        except Exception as e:
            print(f"Could not fetch US Census boundary ({e}); falling back to bbox.")
    else:
        b_file = DATA / "boundary" / f"{CITY}_boundary.geojson"
        b_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            if not b_file.exists():
                url = "https://nominatim.openstreetmap.org/search"
                params = {
                    "q": cfg["osm_query"],
                    "format": "geojson",
                    "polygon_geojson": 1,
                    "limit": 1,
                }
                r = requests.get(url, params=params, headers={"User-Agent": "CS5830-UrbanHeat/1.0"}, timeout=60)
                r.raise_for_status()
                b_file.write_text(r.text, encoding="utf-8")
            gdf = gpd.read_file(b_file).to_crs(EQ)
            city_poly = gdf.geometry.union_all()
            boundary_source = f"OSM administrative boundary for {cfg['name']}"
        except Exception as e:
            print(f"Could not fetch OSM boundary ({e}); falling back to bbox.")

    if city_poly is None:
        xs, ys = to_eq.transform([cfg["bbox"][0], cfg["bbox"][2]], [cfg["bbox"][1], cfg["bbox"][3]])
        city_poly = box(min(xs), min(ys), max(xs), max(ys))

    minx, miny, maxx, maxy = city_poly.bounds
    x0 = math.floor(minx / CELL) * CELL
    y0 = math.floor(miny / CELL) * CELL
    ncols = int(math.ceil((maxx - x0) / CELL))
    nrows = int(math.ceil((maxy - y0) / CELL))
    ncell = ncols * nrows

    cid = np.arange(ncell)
    ix = cid % ncols
    iy = cid // ncols
    cx = x0 + (ix + 0.5) * CELL
    cy = y0 + (iy + 0.5) * CELL

    grid = pd.DataFrame({"cell_id": cid, "ix": ix, "iy": iy, "cx": cx, "cy": cy})
    grid["in_city"] = shapely.contains_xy(city_poly, cx, cy)

    print(f"Boundary: {boundary_source}")
    print(
        f"Grid: {ncols} x {nrows} = {ncell:,} squares of {CELL} m; "
        f"{grid.in_city.sum():,} inside city (~{city_poly.area / 1e6:.0f} km2)"
    )

    meta = dict(x0=x0, y0=y0, ncols=ncols, nrows=nrows, ncell=ncell, bounds=(minx, miny, maxx, maxy))
    return grid, city_poly, meta


def make_cell_indexer(meta):
    x0, y0, ncols, nrows = meta["x0"], meta["y0"], meta["ncols"], meta["nrows"]

    def cell_index(x, y):
        i = np.floor((np.asarray(x) - x0) / CELL).astype(np.int64)
        j = np.floor((np.asarray(y) - y0) / CELL).astype(np.int64)
        ok = (i >= 0) & (i < ncols) & (j >= 0) & (j < nrows)
        return np.where(ok, j * ncols + i, -1)

    return cell_index


def pixel_cells(src, h, w, cell_index, transform=None, crs=None):
    t = transform or src.transform
    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    X = t.a * cols + t.b * rows + t.c
    Y = t.d * cols + t.e * rows + t.f
    tr = Transformer.from_crs(crs or src.crs, EQ, always_xy=True)
    xe, ye = tr.transform(X.ravel(), Y.ravel())
    return cell_index(xe, ye).reshape(h, w)


def cell_mean(cells, values, valid, ncell, min_n):
    m = valid & (cells >= 0)
    n = np.bincount(cells[m], minlength=ncell)
    s = np.bincount(cells[m], weights=values[m], minlength=ncell)
    out = np.full(ncell, np.nan)
    ok = n >= min_n
    out[ok] = s[ok] / n[ok]
    return out, n


# ==============================================================================
# 2. BUILDINGS (GlobalBuildingAtlas LoD1)
# ==============================================================================
def ensure_gba_files():
    odbl_files = list((GBA / "odbl").rglob("*.geojson"))
    poly_files = list((GBA / "lod1" / "Polygon").rglob("*.geojson"))
    height_files = list((GBA / "lod1" / "LoD1").rglob("*.json"))

    if (odbl_files or poly_files) and height_files:
        return

    print("GlobalBuildingAtlas files not found locally. Attempting download from HuggingFace (vitrobot/GBA.LoD1)...")
    try:
        from huggingface_hub import hf_hub_download

        cont = cfg["gba_continent"]
        for tile in cfg["gba_tiles"]:
            for sub, ext, local_sub in [
                (f"odbl/{cont}", "geojson", GBA / "odbl" / cont),
                (f"lod1/Polygon/{cont}", "geojson", GBA / "lod1" / "Polygon" / cont),
                (f"lod1/LoD1/{cont}", "json", GBA / "lod1" / "LoD1" / cont),
            ]:
                local_sub.mkdir(parents=True, exist_ok=True)
                try:
                    hf_hub_download(
                        repo_id="vitrobot/GBA.LoD1",
                        repo_type="dataset",
                        filename=f"{sub}/{tile}.{ext}",
                        local_dir=str(GBA),
                    )
                except Exception as e:
                    print(f"  Note: {sub}/{tile}.{ext} skipped ({e})")
    except Exception as e:
        print(
            f"Automatic GBA download failed ({e}).\n"
            f"Please download tiles {cfg['gba_tiles']} from https://huggingface.co/datasets/vitrobot/GBA.LoD1 "
            f"into {GBA} and re-run."
        )


def process_buildings(grid, meta, cell_index):
    print("\n=== 2. Buildings (GlobalBuildingAtlas) ===")
    bfile = PROC / "buildings.csv.gz"

    if bfile.exists():
        bld = pd.read_csv(bfile)
        print(f"Loaded cached buildings: {len(bld):,}")
    else:
        ensure_gba_files()
        minx, miny, maxx, maxy = meta["bounds"]
        t3857 = Transformer.from_crs(EQ, "EPSG:3857", always_xy=True)
        bx0, by0, bx1, by1 = t3857.transform_bounds(
            minx - 1000, miny - 1000, maxx + 1000, maxy + 1000, densify_pts=21
        )

        FIRST = re.compile(r'"coordinates": \[ \[ \[ (?:\[ )?(-?[\d.eE+-]+), (-?[\d.eE+-]+) \]')
        PROPS = re.compile(r'"properties": \{ "source": "([^"]*)", "id": "([^"]*)", "region": "([^"]*)"')

        def read_footprints(path, chunk_size=100_000):
            lines, keys, seen = [], [], 0
            t0 = time.time()
            with open(path, "r", encoding="utf-8", buffering=1 << 24) as f:
                for line in f:
                    seen += 1
                    if seen % 3_000_000 == 0:
                        print(f"    {seen / 1e6:.0f}M lines read ({time.time() - t0:.0f} s)")
                    m = FIRST.search(line)
                    if not m:
                        continue
                    x, y = float(m.group(1)), float(m.group(2))
                    if bx0 <= x <= bx1 and by0 <= y <= by1:
                        p = PROPS.search(line)
                        if p:
                            lines.append(line.rstrip().rstrip(","))
                            keys.append(p.group(1) + p.group(2) + p.group(3))
                            if len(lines) >= chunk_size:
                                yield lines, keys
                                lines, keys = [], []
            if lines:
                yield lines, keys

        def measure(lines, keys, source_file):
            g = gpd.GeoSeries(shapely.from_geojson(lines), crs="EPSG:3857").to_crs(EQ)
            c = g.centroid
            return pd.DataFrame({
                "key": keys,
                "area_m2": g.area.values,
                "perim_m": g.length.values,
                "x": c.x.values,
                "y": c.y.values,
                "file": source_file,
            })

        parts = []
        fp_paths = sorted((GBA / "odbl").rglob("*.geojson")) + sorted((GBA / "lod1" / "Polygon").rglob("*.geojson"))
        if not fp_paths:
            print("WARNING: No GBA footprint files found. Building columns will be NaN.")
            return grid

        for path in fp_paths:
            print(f"Reading {path.name} ({path.stat().st_size / 1e9:.2f} GB)...")
            for lines, keys in read_footprints(path):
                parts.append(measure(lines, keys, path.parent.parent.name))
                print(f"   kept {sum(len(p) for p in parts):,} buildings so far")

        bld = pd.concat(parts, ignore_index=True).drop_duplicates("key")
        print(f"Buildings in search area: {len(bld):,}")

        need = set(bld["key"])
        HP = re.compile(r'"([^"]+)": \{"height": (-?[\d.eE+-]+), "var": (-?[\d.eE+-]+)\}')
        found = {}
        for path in sorted((GBA / "lod1" / "LoD1").rglob("*.json")):
            print(f"Reading heights from {path.name} ({path.stat().st_size / 1e6:.0f} MB)...")
            t0 = time.time()
            carry = ""
            with open(path, "r", encoding="utf-8") as f:
                while True:
                    block = f.read(64 << 20)
                    if not block:
                        text, done = carry, True
                    else:
                        text = carry + block
                        cut = text.rfind('}, "') + 2
                        carry = text[cut:]
                        text = text[:cut]
                        done = False
                    for k, h, v in HP.findall(text):
                        if k in need:
                            found[k] = (float(h), float(v))
                    if done:
                        break
            print(f"   {len(found):,} heights matched ({time.time() - t0:.0f} s)")

        hv = pd.DataFrame.from_dict(found, orient="index", columns=["height_m", "height_var"]).rename_axis("key").reset_index()
        bld = bld.merge(hv, on="key", how="left")
        bld.to_csv(bfile, index=False)
        print(f"Saved {bfile}")

    b = bld.copy()
    b["cell_id"] = cell_index(b.x, b.y)
    b = b[b.cell_id >= 0]
    big = b.area_m2 > CELL ** 2
    print(f"Dropped {big.sum()} buildings larger than one square ({100 * b.area_m2[big].sum() / max(b.area_m2.sum(), 1):.1f}% of area)")
    b = b[~big]

    b["vol"] = b.area_m2 * b.height_m
    b["has_h"] = b.height_m.notna()
    b["compact"] = 4 * np.pi * b.area_m2 / (b.perim_m ** 2)
    b["tall_area"] = np.where(b.height_m >= TALL_M, b.area_m2, 0.0)
    b["h_area"] = np.where(b.has_h, b.area_m2, 0.0)

    g = b.groupby("cell_id")
    agg = pd.DataFrame({
        "n_buildings": g.size(),
        "footprint_m2": g.area_m2.sum(),
        "volume_m3": g.vol.sum(),
        "mean_height_m": g.height_m.mean(),
        "max_height_m": g.height_m.max(),
        "std_height_m": g.height_m.std(),
        "compactness": g.compact.mean(),
        "missing_height_share": 1.0 - g.has_h.mean(),
    })
    agg["footprint_share"] = agg.footprint_m2 / (CELL ** 2)
    agg["volume_density_m"] = agg.volume_m3 / (CELL ** 2)
    agg["mean_height_w_m"] = b.assign(w=b.height_m * b.area_m2).groupby("cell_id").w.sum() / g.h_area.sum()
    agg["tall_share"] = g.tall_area.sum() / g.h_area.sum()

    grid = grid.merge(agg, left_on="cell_id", right_index=True, how="left")
    for c in ("n_buildings", "footprint_m2", "volume_m3", "footprint_share", "volume_density_m"):
        grid[c] = grid[c].fillna(0.0)

    print(grid.loc[grid.in_city, ["footprint_share", "volume_density_m", "mean_height_m", "tall_share", "compactness"]].describe().round(2))
    return grid


# ==============================================================================
# 3. LANDSAT 8/9 SURFACE TEMPERATURE & NDVI (Planetary Computer)
# ==============================================================================
def fetch_scene_wind_ms(date_str: str, lat: float, lon: float) -> float:
    """Fetches mid-morning (10:00 UTC) 10 m wind speed (m/s) for the Landsat overpass date."""
    try:
        iso_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={lat:.4f}&longitude={lon:.4f}&start_date={iso_date}&end_date={iso_date}"
            f"&hourly=wind_speed_10m&wind_speed_unit=ms"
        )
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        vals = r.json()["hourly"]["wind_speed_10m"]
        return float(vals[10]) if len(vals) > 10 and vals[10] is not None else np.nan
    except Exception:
        return np.nan


def download_and_process_landsat(grid, meta, cell_index):
    print("\n=== 3. Surface Temperature (LST) & Greenness (NDVI) via Planetary Computer ===")
    landsat_dir = DATA / "landsat"
    landsat_dir.mkdir(parents=True, exist_ok=True)

    existing_scenes = sorted(landsat_dir.glob("L*"))
    if not existing_scenes:
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=pc.sign_inplace,
        )
        bbox = cfg["bbox"]
        items = []
        for yr in cfg["years"]:
            m_start, m_end = cfg["summer_months"][0], cfg["summer_months"][-1]
            dt = f"{yr}-{m_start:02d}-01/{yr}-{m_end:02d}-31"
            search = catalog.search(
                collections=["landsat-c2-l2"],
                bbox=bbox,
                datetime=dt,
                query={
                    "eo:cloud_cover": {"lt": MAX_CLOUD_COVER},
                    "platform": {"in": ["landsat-8", "landsat-9"]},
                },
            )
            items.extend(list(search.items()))

        items = sorted(items, key=lambda it: it.properties.get("eo:cloud_cover", 100))[:MAX_SCENES]
        print(f"Found {len(items)} clear summer Landsat scenes. Downloading clipped bands...")

        bbox_geom_4326 = box(*bbox)
        for item in items:
            sc_dir = landsat_dir / item.id
            sc_dir.mkdir(parents=True, exist_ok=True)
            for band in ("lwir11", "red", "nir08", "qa_pixel"):
                out_tif = sc_dir / f"{band}.tif"
                if out_tif.exists():
                    continue
                href = item.assets[band].href
                with rasterio.open(href) as src:
                    geom_proj = gpd.GeoSeries([bbox_geom_4326], crs="EPSG:4326").to_crs(src.crs).iloc[0]
                    out_img, out_trans = mask(src, [mapping(geom_proj)], crop=True)
                    out_meta = src.meta.copy()
                    out_meta.update({"height": out_img.shape[1], "width": out_img.shape[2], "transform": out_trans})
                    with rasterio.open(out_tif, "w", **out_meta) as dst:
                        dst.write(out_img)
        existing_scenes = sorted(landsat_dir.glob("L*"))

    in_city = grid.in_city.values
    ncell = meta["ncell"]
    center_lon = 0.5 * (cfg["bbox"][0] + cfg["bbox"][2])
    center_lat = 0.5 * (cfg["bbox"][1] + cfg["bbox"][3])

    rows, lst_list, anom_list, ndvi_list = [], [], [], []
    for sc in existing_scenes:
        if not (sc / "lwir11.tif").exists():
            continue
        with rasterio.open(sc / "lwir11.tif") as r:
            st = r.read(1).astype("float64")
            h, w = st.shape
            cells = pixel_cells(r, h, w, cell_index)
        with rasterio.open(sc / "red.tif") as r:
            red = r.read(1).astype("float64")
        with rasterio.open(sc / "nir08.tif") as r:
            nir = r.read(1).astype("float64")
        with rasterio.open(sc / "qa_pixel.tif") as r:
            qa = r.read(1)

        bad = (qa & 0b10111111) != 0
        lst = st * 0.00341802 + 149.0 - 273.15
        refl_r = red * 0.0000275 - 0.2
        refl_n = nir * 0.0000275 - 0.2
        ndvi = (refl_n - refl_r) / (refl_n + refl_r + 1e-9)

        ok_t = (~bad) & (st > 0) & (lst > 0) & (lst < 70)
        ok_v = (~bad) & (red > 0) & (nir > 0) & np.isfinite(ndvi) & (ndvi > -1) & (ndvi < 1)

        m_lst, _ = cell_mean(cells, lst, ok_t, ncell, MIN_PIXELS)
        m_ndvi, _ = cell_mean(cells, ndvi, ok_v, ncell, MIN_PIXELS)
        city_mean = np.nanmean(m_lst[in_city])
        if not np.isfinite(city_mean):
            continue

        date_str = sc.name.split("_")[3]
        wind_ms = fetch_scene_wind_ms(date_str, center_lat, center_lon)

        lst_list.append(m_lst)
        anom_list.append(m_lst - city_mean)
        ndvi_list.append(m_ndvi)
        rows.append(
            dict(
                scene=sc.name,
                date=date_str,
                city_mean_lst_c=round(float(city_mean), 2),
                wind_10m_ms=round(wind_ms, 2) if np.isfinite(wind_ms) else np.nan,
                squares_with_data=int(np.isfinite(m_lst[in_city]).sum()),
                of=int(in_city.sum()),
            )
        )
        print(rows[-1])

    scenes_df = pd.DataFrame(rows)
    scenes_df.to_csv(PROC / "landsat_scenes_used.csv", index=False)

    if lst_list:
        grid["lst_c_mean"] = np.nanmean(np.vstack(lst_list), axis=0)
        grid["lst_anom_c"] = np.nanmean(np.vstack(anom_list), axis=0)
        grid["n_scenes"] = np.isfinite(np.vstack(lst_list)).sum(axis=0)
        grid["ndvi_mean"] = np.nanmean(np.vstack(ndvi_list), axis=0)
        print(grid.loc[grid.in_city, ["lst_c_mean", "lst_anom_c", "ndvi_mean", "n_scenes"]].describe().round(2))
    return grid


# ==============================================================================
# 4. TERRAIN / ELEVATION (Copernicus DEM GLO-30 via Planetary Computer)
# ==============================================================================
def download_and_process_dem(grid, meta, cell_index):
    print("\n=== 4. Elevation (Copernicus DEM GLO-30) ===")
    dem_path = DATA / "elevation_cop30.tif"

    if not dem_path.exists():
        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=pc.sign_inplace,
        )
        search = catalog.search(collections=["cop-dem-glo-30"], bbox=cfg["bbox"])
        items = list(search.items())
        srcs = [rasterio.open(it.assets["data"].href) for it in items]
        mosaic, out_trans = merge(srcs, bounds=cfg["bbox"])
        out_meta = srcs[0].meta.copy()
        out_meta.update({"height": mosaic.shape[1], "width": mosaic.shape[2], "transform": out_trans})
        with rasterio.open(dem_path, "w", **out_meta) as dst:
            dst.write(mosaic)
        for s in srcs:
            s.close()

    ncell = meta["ncell"]
    with rasterio.open(dem_path) as r:
        z = r.read(1).astype("float64")
        h, w = z.shape
        cells = pixel_cells(r, h, w, cell_index, crs=r.crs)

    okz = np.isfinite(z) & (z > -100)
    m = okz & (cells >= 0)
    n = np.bincount(cells[m], minlength=ncell)
    s1 = np.bincount(cells[m], weights=z[m], minlength=ncell)
    s2 = np.bincount(cells[m], weights=z[m] ** 2, minlength=ncell)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))

    grid["elev_mean_m"] = np.where(n >= 3, mean, np.nan)
    grid["elev_std_m"] = np.where(n >= 3, sd, np.nan)
    print(grid.loc[grid.in_city, ["elev_mean_m", "elev_std_m"]].describe().round(1))
    return grid


# ==============================================================================
# 5. WIND (Global Wind Atlas 10 m Mean Wind Speed)
# ==============================================================================
def download_and_process_wind(grid, meta, cell_index):
    print("\n=== 5. Wind (Global Wind Atlas 10 m Mean Speed) ===")
    wind_path = DATA / "wind" / f"gwa_wind10m_{cfg['country']}.tif"
    wind_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if not wind_path.exists() and "gwa_wind_url" in cfg:
            download_file(cfg["gwa_wind_url"], wind_path)
        if wind_path.exists():
            with rasterio.open(wind_path) as r:
                geom_proj = gpd.GeoSeries([box(*cfg["bbox"])], crs="EPSG:4326").to_crs(r.crs).iloc[0]
                arr, out_trans = mask(r, [mapping(geom_proj)], crop=True)
                w_arr = arr[0].astype("float64")
                h, w = w_arr.shape
                cells = pixel_cells(r, h, w, cell_index, transform=out_trans, crs=r.crs)
            ok = np.isfinite(w_arr) & (w_arr >= 0) & (w_arr < 50)
            m_wind, _ = cell_mean(cells, w_arr, ok, meta["ncell"], min_n=1)
            grid["wind_mean_10m_ms"] = m_wind
            print(grid.loc[grid.in_city, ["wind_mean_10m_ms"]].describe().round(2))
        else:
            grid["wind_mean_10m_ms"] = np.nan
    except Exception as e:
        print(f"Could not process Global Wind Atlas ({e}); setting wind_mean_10m_ms to NaN.")
        grid["wind_mean_10m_ms"] = np.nan
    return grid


# ==============================================================================
# 6. PEOPLE (US Census ACS vs. WorldPop 100 m for Non-US Cities)
# ==============================================================================
def download_and_process_people(grid, meta, cell_index):
    print("\n=== 6. People (Population & Socioeconomics) ===")
    if cfg["is_us"]:
        tz = next((DATA / "census").glob("tracts_*.zip"))
        acs = next((DATA / "census").glob("acs_income_population_*.csv"))
        tr = gpd.read_file(tz).to_crs(EQ)
        a = pd.read_csv(acs, dtype={"GEOID": str})
        a["median_income"] = a.median_income.where(a.median_income > 0)
        a["population"] = a.population.where(a.population >= 0)
        tr = tr.merge(a[["GEOID", "median_income", "population"]], on="GEOID", how="left")
        tr["pop_density_km2"] = tr.population / (tr.ALAND / 1e6).replace(0, np.nan)
        tr["income_topcoded"] = tr.median_income >= 250001

        pts = gpd.GeoDataFrame(grid[["cell_id"]], geometry=gpd.points_from_xy(grid.cx, grid.cy), crs=EQ)
        j = gpd.sjoin(
            pts,
            tr[["GEOID", "median_income", "population", "pop_density_km2", "income_topcoded", "geometry"]],
            how="left",
            predicate="within",
        ).drop_duplicates("cell_id")
        grid = grid.merge(j.drop(columns=["geometry", "index_right"]), on="cell_id", how="left")
    else:
        wp_path = DATA / "population" / f"{cfg['country'].lower()}_worldpop_2020_100m.tif"
        wp_path.parent.mkdir(parents=True, exist_ok=True)
        download_file(cfg["worldpop_url"], wp_path)

        with rasterio.open(wp_path) as r:
            geom_proj = gpd.GeoSeries([box(*cfg["bbox"])], crs="EPSG:4326").to_crs(r.crs).iloc[0]
            arr, out_trans = mask(r, [mapping(geom_proj)], crop=True)
            pop_arr = arr[0].astype("float64")
            h, w = pop_arr.shape
            cells = pixel_cells(r, h, w, cell_index, transform=out_trans, crs=r.crs)

        ok = np.isfinite(pop_arr) & (pop_arr >= 0)
        m = ok & (cells >= 0)
        pop_sum = np.bincount(cells[m], weights=pop_arr[m], minlength=meta["ncell"])
        grid["population"] = pop_sum
        grid["pop_density_km2"] = pop_sum / ((CELL ** 2) / 1e6)
        grid["median_income"] = np.nan
        print(grid.loc[grid.in_city, ["population", "pop_density_km2"]].describe().round(1))
    return grid


# ==============================================================================
# 7. SAVE PROCESSED DATASET
# ==============================================================================
def save_dataset(grid):
    print("\n=== 7. Saving Processed Dataset ===")
    final = grid[grid.in_city].copy()
    final.to_csv(PROC / "grid.csv", index=False)

    half = CELL / 2.0
    polys = [box(x - half, y - half, x + half, y + half) for x, y in zip(final.cx, final.cy)]
    try:
        gpd.GeoDataFrame(final, geometry=polys, crs=EQ).to_file(PROC / "grid.gpkg", driver="GPKG")
    except Exception as e:
        print(f"Could not write grid.gpkg ({e}); grid.csv was saved.")

    print(f"Saved {len(final):,} squares to {PROC.resolve()}")
    return final


# ==============================================================================
# 8. EXPLORATORY CHARTS (INCLUDING WIND ANALYSIS)
# ==============================================================================
def make_static_charts(grid, meta):
    print("\n=== 8. Generating Exploratory Charts ===")
    ncols, nrows = meta["ncols"], meta["nrows"]
    in_city = grid.in_city.values

    def to_2d(col):
        arr = np.full(meta["ncell"], np.nan)
        vals = grid[col].values
        arr[in_city] = vals[in_city]
        return arr.reshape(nrows, ncols)[::-1, :]  # flip Y so north is up

    # --- Chart 1: 6-Panel Aligned City Maps (Process_Data Style) ---
    panels = [
        ("lst_anom_c", "Surface Temp Anomaly (°C)", "RdBu_r"),
        ("ndvi_mean", "Greenness (NDVI)", "YlGn"),
        ("volume_density_m", "Building Volume Density (m)", "magma_r"),
        ("footprint_share", "Building Footprint Share", "inferno_r"),
        ("pop_density_km2", "Population Density (per km²)", "viridis"),
        ("wind_mean_10m_ms", "Mean Wind Speed 10 m (m/s)", "PuBu"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    for ax, (col, title, cmap) in zip(axes.ravel(), panels):
        if col not in grid.columns or grid.loc[in_city, col].isna().all():
            ax.set_title(f"{title} (no data)")
            ax.axis("off")
            continue
        vmin, vmax = get_color_bounds(grid.loc[in_city, col], col)
        im = ax.imshow(to_2d(col), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"{cfg['name']} — 250 m Grid Overview", fontsize=16, fontweight="bold")
    fig.savefig(CHARTS / f"{CITY}_6panel_maps.png", dpi=200)
    plt.close(fig)

    # --- Chart 2: Key Relationships (LST Anomaly vs. Urban Form & Greenness) ---
    df = grid[grid.in_city].dropna(subset=["lst_anom_c", "ndvi_mean"]).copy()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)

    hb1 = axes[0].hexbin(df["ndvi_mean"], df["lst_anom_c"], gridsize=40, cmap="YlOrRd", mincnt=5)
    axes[0].set_xlabel("NDVI (Greenness)")
    axes[0].set_ylabel("LST Anomaly (°C)")
    axes[0].set_title("Heat vs. Vegetation")
    plt.colorbar(hb1, ax=axes[0], label="Grid cells")

    if "footprint_share" in df.columns and df["footprint_share"].notna().any():
        hb2 = axes[1].hexbin(df["footprint_share"], df["lst_anom_c"], gridsize=40, cmap="YlOrRd", mincnt=5)
        axes[1].set_xlabel("Building Footprint Share")
        axes[1].set_ylabel("LST Anomaly (°C)")
        axes[1].set_title("Heat vs. Building Coverage")
        plt.colorbar(hb2, ax=axes[1], label="Grid cells")

    if "mean_height_m" in df.columns and df["mean_height_m"].notna().any():
        sub = df.dropna(subset=["mean_height_m"])
        sub = sub[sub["mean_height_m"] < 60]
        sc = axes[2].scatter(
            sub["mean_height_m"], sub["lst_anom_c"], c=sub["ndvi_mean"],
            cmap="YlGn", s=6, alpha=0.5, vmin=0.1, vmax=0.7
        )
        axes[2].set_xlabel("Mean Building Height (m)")
        axes[2].set_ylabel("LST Anomaly (°C)")
        axes[2].set_title("Heat vs. Height (colored by NDVI)")
        plt.colorbar(sc, ax=axes[2], label="NDVI")

    fig.suptitle(f"{cfg['name']} — Drivers of Summer Surface Heat", fontsize=15, fontweight="bold")
    fig.savefig(CHARTS / f"{CITY}_heat_relationships.png", dpi=200)
    plt.close(fig)

    # --- Chart 3: Wind Analysis (Spatial GWA Map + Scene-Day Control + Heat vs. Wind) ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)

    # Panel A: Spatial map of Global Wind Atlas 10 m mean wind speed
    if "wind_mean_10m_ms" in grid.columns and grid.loc[in_city, "wind_mean_10m_ms"].notna().any():
        wmin, wmax = get_color_bounds(grid.loc[in_city, "wind_mean_10m_ms"], "wind_mean_10m_ms")
        im_w = axes[0].imshow(to_2d("wind_mean_10m_ms"), cmap="PuBu", vmin=wmin, vmax=wmax, interpolation="nearest")
        axes[0].set_title("Global Wind Atlas 10 m Mean Wind (m/s)", fontweight="bold")
        axes[0].axis("off")
        plt.colorbar(im_w, ax=axes[0], fraction=0.046, pad=0.04, label="m/s")
    else:
        axes[0].set_title("Global Wind Atlas (no data)")
        axes[0].axis("off")

    # Panel B: Scene-day overpass wind control (from landsat_scenes_used.csv)
    scenes_path = PROC / "landsat_scenes_used.csv"
    if scenes_path.exists():
        scenes = pd.read_csv(scenes_path).dropna(subset=["wind_10m_ms", "city_mean_lst_c"])
        if len(scenes) > 0:
            axes[1].scatter(scenes["wind_10m_ms"], scenes["city_mean_lst_c"], s=70, color="#d95f02", zorder=3)
            for _, r in scenes.iterrows():
                axes[1].annotate(
                    str(r["date"]),
                    (r["wind_10m_ms"], r["city_mean_lst_c"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8,
                )
            if len(scenes) >= 3 and scenes["wind_10m_ms"].nunique() > 1:
                m_slope, b_int = np.polyfit(scenes["wind_10m_ms"], scenes["city_mean_lst_c"], 1)
                xs = np.linspace(scenes["wind_10m_ms"].min(), scenes["wind_10m_ms"].max(), 50)
                axes[1].plot(xs, m_slope * xs + b_int, linestyle="--", color="gray", alpha=0.8)
                r_val = scenes["wind_10m_ms"].corr(scenes["city_mean_lst_c"])
                axes[1].set_title(f"Scene-Day Control: Heat vs. Wind (r = {r_val:.2f})", fontweight="bold")
            else:
                axes[1].set_title("Scene-Day Control: Heat vs. Overpass Wind", fontweight="bold")
            axes[1].set_xlabel("Overpass Wind Speed at 10 m (m/s)")
            axes[1].set_ylabel("City Mean Surface Temp (°C)")
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].set_title("Scene-Day Wind Control (no valid scenes)")
            axes[1].axis("off")
    else:
        axes[1].set_title("Scene-Day Wind Control (no scenes file)")
        axes[1].axis("off")

    # Panel C: Grid-level LST Anomaly vs. Global Wind Atlas 10 m Mean Wind
    wdf = df.dropna(subset=["wind_mean_10m_ms", "lst_anom_c"])
    if len(wdf) > 20:
        hb_w = axes[2].hexbin(wdf["wind_mean_10m_ms"], wdf["lst_anom_c"], gridsize=35, cmap="PuBu", mincnt=5)
        r_gw = wdf["wind_mean_10m_ms"].corr(wdf["lst_anom_c"])
        axes[2].set_xlabel("10 m Mean Wind Speed (m/s)")
        axes[2].set_ylabel("LST Anomaly (°C)")
        axes[2].set_title(f"Grid Heat Anomaly vs. Mean Wind (r = {r_gw:.2f})", fontweight="bold")
        plt.colorbar(hb_w, ax=axes[2], label="Grid cells")
    else:
        axes[2].set_title("Grid Heat vs. Wind (no data)")
        axes[2].axis("off")

    fig.suptitle(f"{cfg['name']} — Wind Control & Spatial Wind Analysis", fontsize=15, fontweight="bold")
    fig.savefig(CHARTS / f"{CITY}_wind_analysis.png", dpi=200)
    plt.close(fig)

    # --- Chart 4: Correlation Matrix ---
    corr_cols = [
        c for c in [
            "lst_anom_c", "ndvi_mean", "footprint_share", "volume_density_m",
            "mean_height_m", "tall_share", "compactness", "elev_mean_m",
            "wind_mean_10m_ms", "pop_density_km2", "median_income"
        ]
        if c in df.columns and df[c].notna().sum() > 50
    ]
    fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(f"{cfg['name']} — Pearson Correlation Matrix (250 m Grid)", fontsize=13, fontweight="bold")
    fig.savefig(CHARTS / f"{CITY}_correlation_matrix.png", dpi=200)
    plt.close(fig)
    print(f"Saved static charts to {CHARTS.resolve()}")


# ==============================================================================
# 9. INTERACTIVE TOGGLEABLE OVERLAY MAP (WITH WIND LAYER)
# ==============================================================================
def make_interactive_overlay_map(grid, meta):
    """
    Creates an interactive Folium map with toggleable raster layers so planners can
    overlay Surface Temperature, NDVI, Building Volume/Height, Wind, and Population Density.
    """
    print("\n=== 9. Generating Interactive Toggleable Overlay Map ===")
    ncols, nrows = meta["ncols"], meta["nrows"]
    x0, y0 = meta["x0"], meta["y0"]
    in_city = grid.in_city.values

    to_wgs = Transformer.from_crs(EQ, "EPSG:4326", always_xy=True)
    lon_min, lat_min, lon_max, lat_max = to_wgs.transform_bounds(
        x0, y0, x0 + ncols * CELL, y0 + nrows * CELL
    )
    bounds = [[lat_min, lon_min], [lat_max, lon_max]]
    center = [0.5 * (lat_min + lat_max), 0.5 * (lon_min + lon_max)]

    m = folium.Map(location=center, zoom_start=10, tiles="CartoDB positron")

    overlay_specs = [
        ("lst_anom_c", "Surface Temp Anomaly (°C)", "RdBu_r", True),
        ("ndvi_mean", "Greenness (NDVI)", "YlGn", False),
        ("volume_density_m", "Building Volume Density (m)", "magma_r", False),
        ("tall_share", "Tall Building Share (>=15 m)", "PuRd", False),
        ("wind_mean_10m_ms", "Mean Wind Speed 10 m (m/s)", "PuBu", False),
        ("pop_density_km2", "Population Density (per km²)", "viridis", False),
    ]

    for col, label, cmap_name, show_default in overlay_specs:
        if col not in grid.columns or grid.loc[in_city, col].isna().all():
            continue
        arr = np.full(meta["ncell"], np.nan)
        arr[in_city] = grid[col].values[in_city]
        img_2d = arr.reshape(nrows, ncols)[::-1, :]

        vmin, vmax = get_color_bounds(grid.loc[in_city, col], col)
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
        cmap = plt.get_cmap(cmap_name)
        rgba = cmap(norm(img_2d))
        rgba[np.isnan(img_2d), 3] = 0.0  # fully transparent outside city / missing

        png_path = CHARTS / f"overlay_{col}.png"
        plt.imsave(png_path, rgba)

        ImageOverlay(
            name=label,
            image=str(png_path),
            bounds=bounds,
            opacity=0.65,
            interactive=True,
            show=show_default,
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    out_html = PROC / f"{CITY}_overlay_map.html"
    m.save(str(out_html))
    print(f"Saved interactive overlay map to {out_html.resolve()}")


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
def main():
    grid, city_poly, meta = build_study_area_and_grid()
    cell_index = make_cell_indexer(meta)

    grid = process_buildings(grid, meta, cell_index)
    grid = download_and_process_landsat(grid, meta, cell_index)
    grid = download_and_process_dem(grid, meta, cell_index)
    grid = download_and_process_wind(grid, meta, cell_index)
    grid = download_and_process_people(grid, meta, cell_index)

    save_dataset(grid)
    make_static_charts(grid, meta)
    make_interactive_overlay_map(grid, meta)
    print("\nPipeline complete!")


if __name__ == "__main__":
    main()