#!/usr/bin/env python3
"""Download, process and plot heat drivers for the largest US cities in one go.

For each city this builds a 250 m grid (same method as process_data.ipynb) with only the columns the
coefficient plot needs, fits one regression per city, and draws one chart of the per-city coefficients.

    heat (lst_anom_c)  ~  footprint share + mean building height (area-weighted) + compactness
                          + greenness (NDVI) + wind speed + elevation        (all standardised within the city)

Data sources (all read remotely; only the needed window/rows are transferred):
  * City list:   Census population estimates for incorporated places (no API key needed)
  * Boundaries:  Census cartographic boundary places file (one national file, downloaded once)
  * Buildings:   GlobalBuildingAtlas LoD1 as GeoParquet on Source Cooperative (polygons + heights);
                 only the row groups that overlap the city are read
  * Heat, NDVI:  Landsat 8/9 Collection 2 Level-2 on Microsoft Planetary Computer (summer scenes)
  * Terrain:     USGS 3DEP bare-earth DEM 30 m on Planetary Computer (elevation, and sun exposure from slope
                 and aspect at each Landsat acquisition's sun position)
  * Wind:        Global Wind Atlas mean wind speed at 10 m (US file, windowed read)

Outputs (under data/top50/):
  cities.csv                    the cities, population and boundary ids
  <city>/grid.csv               one row per 250 m square inside the city
  <city>/meta.json              timings, scenes used, counts
  run_summary.csv               status of every city in the last run
  coefficients.csv              per-city regression coefficients (+ Pearson r for reference)
  coefficients_sun.csv          same, with sun exposure as a control (--sun)
  robustness_sun.csv            coefficients without sun / with sun / near-flat squares only (--sun)
  ../../top50_coefficients.png  the chart

Usage:
  python top50_heat.py                         # all 50 cities (skips cities already done), then the chart
  python top50_heat.py --cities chicago,houston
  python top50_heat.py --plot-only             # refit and redraw from the saved grids
  python top50_heat.py --plot-only --style box # box-and-whisker version of the chart
  python top50_heat.py --plot-only --style strip # city dots only, no summary marks
  python top50_heat.py --force                 # reprocess cities even if grid.csv exists
  python top50_heat.py --plot-only --sun       # chart with terrain sun exposure as a control (+ flat-ground check)
"""
import os

# GDAL settings for fast remote reads of cloud-optimised GeoTIFFs. Must be set before rasterio is imported.
for k, v in dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES',
                 GDAL_HTTP_MULTIPLEX='YES', GDAL_HTTP_VERSION='2', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.TIF',
                 GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='2', VSI_CACHE='TRUE').items():
    os.environ.setdefault(k, v)

import argparse, json, re, threading, time, traceback, warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np, pandas as pd, geopandas as gpd, shapely, shapely.geometry, requests
import pyarrow as pa, pyarrow.compute as pc_, pyarrow.fs as pafs, pyarrow.parquet as pq
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds, WindowError
from rasterio.transform import rowcol
from pyproj import Transformer
import planetary_computer as planetary, pystac_client

# ----------------------------------------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'top50'
SHARED = OUT / '_shared'
FIGURE = ROOT / 'top50_coefficients.png'

N_CITIES = 50
POP_YEAR = 2024            # Census population estimate (vintage) used to rank cities
BOUNDARY_YEAR = 2024       # cartographic boundary file year (falls back one year if missing)
EQ = 'EPSG:5070'           # equal-area projection for the grid (contiguous US)
CELL = 250                 # grid square size (m)
BBOX_MARGIN = 0.01         # degrees added around the city boundary

YEARS = range(2020, 2025)  # summers searched for Landsat scenes
SUMMER = (6, 7, 8)
SCENES_PER_YEAR = 3        # clearest usable acquisitions kept per summer
CANDIDATES_PER_YEAR = 6    # acquisitions per summer whose cloud mask is checked
MAX_CLOUD = 20             # scene-level cloud cover limit (%) for candidates
MIN_COVERAGE = 0.80        # an acquisition must have clear pixels for this share of built-up squares
SUN_SMOOTH_M = 60          # smoothing (m) of the bare-earth DEM before slopes are measured
MIN_PIXELS = 25            # valid 30 m pixels a square needs (of about 69) to get a value

FLAT_SUN_TOL = 0.05        # robustness check keeps squares whose sun exposure is within 5% of flat ground
MIN_FOOTPRINT = 0.02       # squares used in the regression need buildings covering >= 2% of the area
VARS = ['footprint_share', 'mean_height_w_m', 'compactness', 'ndvi_mean', 'wind_speed_ms', 'elev_mean_m']
LABEL = {'footprint_share': 'Building footprint share', 'mean_height_w_m': 'Mean building height (m)',
         'compactness': 'Building compactness (1 = round)', 'ndvi_mean': 'Greenness (NDVI)',
         'wind_speed_ms': 'Wind speed (m/s)', 'elev_mean_m': 'Elevation (m)',
         'sun_exposure': 'Sun exposure from terrain (1 = flat)'}

STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1'
GBA_BUCKET = 'us-west-2.opendata.source.coop/tge-labs/globalbuildingatlas-lod1'
WIND_API = 'https://globalwindatlas.info/api/gis/country/USA/wind-speed/10'
LANDSAT_BANDS = ['lwir11', 'red', 'nir08', 'qa_pixel']
QA_BAD = 0b10111111        # fill, dilated cloud, cirrus, cloud, shadow, snow, water (bit 6 = clear is not "bad")


def log(slug, *msg):
    print(f'[{slug}]', *msg, flush=True)


def download(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, 'wb') as f:
            for part in r.iter_content(1 << 20):
                f.write(part)
    tmp.rename(dest)
    return dest


def retry(fn, tries=4, wait=3):
    for k in range(tries):
        try:
            return fn()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(wait * (k + 1))


# ----------------------------------------------------------------------------------------------------------
# City list and boundaries
# ----------------------------------------------------------------------------------------------------------
def clean_place_name(name):
    """'Nashville-Davidson metropolitan government (balance), Tennessee' -> 'Nashville-Davidson'."""
    n = name.split(',')[0]
    n = re.sub(r'\s*\(balance\)', '', n)
    n = re.sub(r'\s+(city|town|village|CDP|municipality|metropolitan government|metro government|'
               r'consolidated government|unified government)$', '', n)
    return n.replace('Urban Honolulu', 'Honolulu').strip()


def get_cities(n):
    """Top-n incorporated US places by Census population estimate, with their boundaries in EQ.
    (Same basis as the Census Bureau's city rankings; consolidated cities use their 'balance' part,
    e.g. Indianapolis, Nashville, Louisville, matching the boundary file.)"""
    url = (f'https://www2.census.gov/programs-surveys/popest/datasets/2020-{POP_YEAR}/cities/totals/'
           f'sub-est{POP_YEAR}.csv')
    est = pd.read_csv(download(url, SHARED / Path(url).name), encoding='latin-1', dtype=str)
    est = est[est.SUMLEV == '162'].copy()                       # incorporated places
    est['GEOID'] = est.STATE.str.zfill(2) + est.PLACE.str.zfill(5)
    est['population'] = est[f'POPESTIMATE{POP_YEAR}'].astype(int)
    top = est.drop_duplicates('GEOID').nlargest(n, 'population')[['GEOID', 'NAME', 'STNAME', 'population']].copy()
    top['name'] = top.NAME.map(clean_place_name)
    top['slug'] = top.name.str.lower().str.replace(r'[^a-z0-9]+', '-', regex=True).str.strip('-')

    for yr in (BOUNDARY_YEAR, BOUNDARY_YEAR - 1):
        url = f'https://www2.census.gov/geo/tiger/GENZ{yr}/shp/cb_{yr}_us_place_500k.zip'
        try:
            places = gpd.read_file(download(url, SHARED / Path(url).name))
            break
        except requests.HTTPError as e:
            print('boundary file for', yr, 'not available:', e)
    places = places[places.GEOID.isin(top.GEOID)].to_crs(EQ)[['GEOID', 'geometry']]
    cities = top.merge(places, on='GEOID', how='left')
    missing = cities[cities.geometry.isna()]
    if len(missing):
        print('No boundary found for:', ', '.join(missing.NAME), '- skipping them')
    return gpd.GeoDataFrame(cities.dropna(subset=['geometry']), geometry='geometry', crs=EQ).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------
# Grid
# ----------------------------------------------------------------------------------------------------------
class Grid:
    def __init__(self, poly):
        minx, miny, maxx, maxy = poly.bounds
        self.x0, self.y0 = np.floor(minx / CELL) * CELL, np.floor(miny / CELL) * CELL
        self.ncols = int(np.ceil((maxx - self.x0) / CELL))
        self.nrows = int(np.ceil((maxy - self.y0) / CELL))
        self.ncell = self.ncols * self.nrows
        cid = np.arange(self.ncell)
        self.ix, self.iy = cid % self.ncols, cid // self.ncols
        self.cx, self.cy = self.x0 + (self.ix + 0.5) * CELL, self.y0 + (self.iy + 0.5) * CELL
        self.in_city = shapely.contains_xy(poly, self.cx, self.cy)
        self._maps, self._lock = {}, threading.Lock()

    def cell_index(self, x, y):
        i = np.floor((np.asarray(x) - self.x0) / CELL).astype(np.int64)
        j = np.floor((np.asarray(y) - self.y0) / CELL).astype(np.int64)
        ok = (i >= 0) & (i < self.ncols) & (j >= 0) & (j < self.nrows)
        return np.where(ok, j * self.ncols + i, -1)

    def pixel_cells(self, transform, crs, shape):
        """Grid cell id of every pixel centre of a raster window (flattened, -1 = outside). Cached."""
        key = (str(crs), tuple(transform)[:6], shape)
        with self._lock:
            if key in self._maps:
                return self._maps[key]
        h, w = shape
        cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        X = transform.c + transform.a * cols + transform.b * rows
        Y = transform.f + transform.d * cols + transform.e * rows
        xe, ye = Transformer.from_crs(crs, EQ, always_xy=True).transform(X.ravel(), Y.ravel())
        cells = self.cell_index(xe, ye).astype(np.int32)
        with self._lock:
            self._maps[key] = cells
        return cells

    def sums(self, cells, values, valid):
        m = valid & (cells >= 0)
        return (np.bincount(cells[m], weights=values[m], minlength=self.ncell),
                np.bincount(cells[m], minlength=self.ncell).astype(np.float64))


def ratio(s, n, min_n=1):
    out = np.full(len(s), np.nan)
    ok = n >= min_n
    out[ok] = s[ok] / n[ok]
    return out


# ----------------------------------------------------------------------------------------------------------
# Buildings: GlobalBuildingAtlas LoD1 GeoParquet, reading only row groups that overlap the city
# ----------------------------------------------------------------------------------------------------------
def gba_tiles(bbox):
    """Names of the 5 x 5 degree GBA tiles overlapping bbox, e.g. w090_n45_w085_n40."""
    ew = lambda v: ('e' if v >= 0 else 'w') + f'{abs(v):03d}'
    ns = lambda v: ('n' if v >= 0 else 's') + f'{abs(v):02d}'
    w, s, e, n = bbox
    for lon in range(int(np.floor(w / 5)) * 5, int(np.ceil(e / 5)) * 5, 5):
        for lat in range(int(np.floor(s / 5)) * 5, int(np.ceil(n / 5)) * 5, 5):
            yield f'{ew(lon)}_{ns(lat + 5)}_{ew(lon + 5)}_{ns(lat)}'


def read_buildings(slug, bbox, threads):
    """Per-building area, perimeter, centroid (in EQ) and height for buildings whose bbox overlaps bbox."""
    W, S, E, N = bbox
    s3 = pafs.S3FileSystem(anonymous=True, region='us-west-2')
    local = threading.local()
    to_eq = Transformer.from_crs('EPSG:4326', EQ, always_xy=True)

    def measure(path, g):
        if getattr(local, 'path', None) != path:
            local.pf, local.path = pq.ParquetFile(s3.open_input_file(path)), path
        t = retry(lambda: local.pf.read_row_group(g, columns=['source', 'id', 'height', 'bbox', 'geometry']))
        b = t.column('bbox')
        f = lambda name: pc_.struct_field(b, name)
        keep = pc_.and_(pc_.and_(pc_.less_equal(f('xmin'), E), pc_.greater_equal(f('xmax'), W)),
                        pc_.and_(pc_.less_equal(f('ymin'), N), pc_.greater_equal(f('ymax'), S)))
        t = t.filter(keep)
        if t.num_rows == 0:
            return None
        geom = shapely.from_wkb(t.column('geometry').to_numpy(zero_copy_only=False))
        geom = shapely.transform(geom, lambda xy: np.column_stack(to_eq.transform(xy[:, 0], xy[:, 1])))
        c = shapely.centroid(geom)
        return pd.DataFrame({'key': (t.column('source').to_pandas() + ':' + t.column('id').to_pandas()).values,
                             'area_m2': shapely.area(geom), 'perim_m': shapely.length(geom),
                             'x': shapely.get_x(c), 'y': shapely.get_y(c),
                             'height_m': t.column('height').to_numpy(zero_copy_only=False)})

    jobs, mb = [], 0.0
    for tile in gba_tiles(bbox):
        path = f'{GBA_BUCKET}/{tile}.parquet'
        if s3.get_file_info(path).type == pafs.FileType.NotFound:
            continue
        md = pq.ParquetFile(s3.open_input_file(path)).metadata
        ci = {md.row_group(0).column(i).path_in_schema: i for i in range(md.row_group(0).num_columns)}
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            st = lambda name: rg.column(ci[name]).statistics
            try:
                hit = st('bbox.xmin').min <= E and st('bbox.xmax').max >= W and st('bbox.ymin').min <= N and st('bbox.ymax').max >= S
            except AttributeError:      # no statistics: read it to be safe
                hit = True
            if hit:
                jobs.append((path, g))
                mb += sum(rg.column(ci[c]).total_compressed_size for c in ci if not c.startswith(('var', 'region'))) / 1e6
    log(slug, f'buildings: reading {len(jobs)} row groups (~{mb:.0f} MB)')
    jobs.sort()
    with ThreadPoolExecutor(threads) as ex:
        parts = [p for p in ex.map(lambda j: measure(*j), jobs) if p is not None]
    bld = pd.concat(parts, ignore_index=True).drop_duplicates('key')
    bld.loc[bld.height_m < 0, 'height_m'] = np.nan          # -999 = no height
    return bld


def building_metrics(grid, bld):
    b = bld.assign(cell=grid.cell_index(bld.x, bld.y))
    b = b[(b.cell >= 0) & (b.area_m2 <= CELL ** 2)]           # a footprint bigger than a square would distort its centre square
    cell, A, h = b.cell.values, b.area_m2.values, b.height_m.values
    has_h = np.isfinite(h)
    count = np.bincount(cell, minlength=grid.ncell).astype(float)
    fp = np.bincount(cell, weights=A, minlength=grid.ncell)
    a_h = np.bincount(cell[has_h], weights=A[has_h], minlength=grid.ncell)
    vol = np.bincount(cell[has_h], weights=(A * h)[has_h], minlength=grid.ncell)
    compact = np.bincount(cell, weights=4 * np.pi * A / b.perim_m.values ** 2, minlength=grid.ncell)
    return pd.DataFrame({
        'n_buildings': count,
        'footprint_share': fp / CELL ** 2,
        'mean_height_w_m': ratio(vol, a_h, 1e-9),
        'compactness': ratio(compact, count),
        'volume_density_m': vol / CELL ** 2,
        'missing_height_share': 1 - ratio(a_h, fp, 1e-9),
    })


# ----------------------------------------------------------------------------------------------------------
# Landsat: summer surface temperature and NDVI
# ----------------------------------------------------------------------------------------------------------
def read_window(href, bbox, fill=0):
    """Read the bbox window of a COG band. Parts of the window outside the scene are filled with `fill`,
    so every scene in the same projection gives the same window (and the pixel->cell map can be reused)."""
    with rasterio.open(href) as src:
        b = transform_bounds('EPSG:4326', src.crs, *bbox, densify_pts=21)
        full = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        full = Window(int(full.col_off), int(full.row_off), int(full.width), int(full.height))
        try:
            inter = full.intersection(Window(0, 0, src.width, src.height))
        except WindowError:
            return None
        inter = Window(int(inter.col_off), int(inter.row_off), int(inter.width), int(inter.height))
        data = src.read(1, window=inter)
        out = np.full((full.height, full.width), fill, dtype=data.dtype)
        r0, c0 = inter.row_off - full.row_off, inter.col_off - full.col_off
        out[r0:r0 + data.shape[0], c0:c0 + data.shape[1]] = data
        return out, src.window_transform(full), src.crs


def landsat_groups(bbox):
    """Summer Landsat 8/9 items grouped into acquisitions: same day and same orbit path (adjacent rows are
    pieces of one pass, minutes apart, so they are combined)."""
    cat = retry(lambda: pystac_client.Client.open(STAC, modifier=planetary.sign_inplace))
    groups = {}
    for y in YEARS:
        search = cat.search(collections=['landsat-c2-l2'], bbox=bbox, datetime=f'{y}-{SUMMER[0]:02d}-01/{y}-{SUMMER[-1]:02d}-31',
                            query={'eo:cloud_cover': {'lt': MAX_CLOUD}, 'platform': {'in': ['landsat-8', 'landsat-9']}})
        for it in retry(lambda: list(search.items())):
            if it.datetime.month in SUMMER and all(b in it.assets for b in LANDSAT_BANDS):
                groups.setdefault((it.datetime.date(), it.properties.get('landsat:wrs_path')), []).append(it)
    out = [dict(date=d, path=p, items=its, cloud=float(np.mean([i.properties['eo:cloud_cover'] for i in its])))
           for (d, p), its in groups.items()]
    return sorted(out, key=lambda g: (g['date'].year, g['cloud']))


def landsat_metrics(slug, grid, bbox, built, threads):
    """Per-square mean LST (C), LST anomaly vs the city mean of each acquisition, and NDVI, averaged over acquisitions."""
    groups = landsat_groups(bbox)
    # Drop acquisitions whose scene outlines cannot reach MIN_COVERAGE (city on the edge of an orbit path):
    # free to check, since the outline comes with the search results.
    lon, lat = Transformer.from_crs(EQ, 'EPSG:4326', always_xy=True).transform(grid.cx[built], grid.cy[built])
    for g in groups:
        outline = shapely.union_all([shapely.geometry.shape(it.geometry) for it in g['items']])
        g['outline_coverage'] = float(shapely.contains_xy(outline, lon, lat).mean())
    reachable = [g for g in groups if g['outline_coverage'] >= MIN_COVERAGE]
    cands = [g for y in YEARS for g in [g for g in reachable if g['date'].year == y][:CANDIDATES_PER_YEAR]]
    log(slug, f'landsat: {len(groups)} summer acquisitions found, {len(reachable)} cover the city, checking cloud masks of {len(cands)}')

    # 1) Cloud masks only (one small band) -> which acquisitions see enough of the built-up city
    def skip_broken(job):
        # A few files on Planetary Computer are broken (e.g. an HTML page instead of a TIFF), or a read is cut
        # short. Skip that scene instead of failing the whole city.
        def wrapped(it):
            try:
                return job(it)
            except Exception as e:
                log(slug, f'skipping unreadable scene {it.id}: {str(e)[:120]}')
                return it.id, None
        return wrapped

    def qa_job(it):
        r = retry(lambda: read_window(it.assets['qa_pixel'].href, bbox, fill=1))
        if r is None:
            return it.id, None
        qa, tr, crs = r
        bad = ((qa & QA_BAD) != 0).ravel()
        cells = grid.pixel_cells(tr, crs, qa.shape)
        clear = np.bincount(cells[(~bad) & (cells >= 0)], minlength=grid.ncell)
        return it.id, dict(bad=np.packbits(bad), n=bad.size, tr=tr, crs=crs, shape=qa.shape, clear=clear)

    with ThreadPoolExecutor(threads) as ex:
        qa = dict(ex.map(skip_broken(qa_job), [it for g in cands for it in g['items']]))
    for g in cands:
        clear = [qa[it.id]['clear'] for it in g['items'] if qa.get(it.id)]
        g['coverage'] = float((np.max(clear, axis=0)[built] >= MIN_PIXELS).mean()) if clear else 0.0
    chosen = [g for y in YEARS for g in [g for g in cands if g['date'].year == y and g['coverage'] >= MIN_COVERAGE][:SCENES_PER_YEAR]]
    if not chosen:
        raise RuntimeError(f'no Landsat acquisition covers {MIN_COVERAGE:.0%} of the built-up squares')
    log(slug, f'landsat: using {len(chosen)} acquisitions; reading thermal, red and NIR')

    # 2) Thermal, red and NIR for the chosen acquisitions -> per-square sums
    def band_job(it):
        q = qa[it.id]
        if q is None:
            return it.id, None
        st, red, nir = (retry(lambda b=b: read_window(it.assets[b].href, bbox))[0].ravel().astype(np.float64)
                        for b in ('lwir11', 'red', 'nir08'))
        bad = np.unpackbits(q['bad'], count=q['n']).astype(bool)
        cells = grid.pixel_cells(q['tr'], q['crs'], q['shape'])
        lst = st * 0.00341802 + 149.0 - 273.15
        rr, rn = red * 0.0000275 - 0.2, nir * 0.0000275 - 0.2
        with np.errstate(invalid='ignore', divide='ignore'):
            ndvi = (rn - rr) / (rn + rr)
        ok_t = ~bad & (st > 0) & (lst > 0) & (lst < 70)
        ok_v = ~bad & (red > 0) & (nir > 0) & np.isfinite(ndvi) & (ndvi > -1) & (ndvi < 1)
        return it.id, grid.sums(cells, lst, ok_t) + grid.sums(cells, ndvi, ok_v)

    with ThreadPoolExecutor(threads) as ex:
        res = dict(ex.map(skip_broken(band_job), [it for g in chosen for it in g['items']]))

    idx = np.arange(grid.ncell)
    lst_l, anom_l, ndvi_l, log_rows = [], [], [], []
    for g in chosen:
        rs = [res[it.id] for it in g['items'] if res.get(it.id)]
        if not rs:
            continue
        S = np.stack([r[0] for r in rs]); Nn = np.stack([r[1] for r in rs]); best = Nn.argmax(0)   # overlapping rows: take the piece with more pixels
        m_lst = np.where(Nn[best, idx] >= MIN_PIXELS, S[best, idx] / np.maximum(Nn[best, idx], 1), np.nan)
        S = np.stack([r[2] for r in rs]); Nn = np.stack([r[3] for r in rs]); best = Nn.argmax(0)
        m_ndvi = np.where(Nn[best, idx] >= MIN_PIXELS, S[best, idx] / np.maximum(Nn[best, idx], 1), np.nan)
        city_mean = np.nanmean(m_lst[grid.in_city])
        lst_l.append(m_lst); anom_l.append(m_lst - city_mean); ndvi_l.append(m_ndvi)
        log_rows.append(dict(date=str(g['date']), path=g['path'], scenes=[it.id for it in g['items']],
                             sun_azimuth=float(np.mean([it.properties['view:sun_azimuth'] for it in g['items']])),
                             sun_elevation=float(np.mean([it.properties['view:sun_elevation'] for it in g['items']])),
                             cloud=round(g['cloud'], 2), coverage=round(g['coverage'], 3), city_mean_lst_c=round(float(city_mean), 2)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)      # all-NaN squares (e.g. water) give NaN, which is wanted
        out = pd.DataFrame({'lst_c_mean': np.nanmean(lst_l, axis=0), 'lst_anom_c': np.nanmean(anom_l, axis=0),
                            'n_scenes': np.isfinite(lst_l).sum(axis=0), 'ndvi_mean': np.nanmean(ndvi_l, axis=0)})
    cand_rows = [dict(date=str(g['date']), path=g['path'], cloud=round(g['cloud'], 2), coverage=round(g['coverage'], 3)) for g in cands]
    return out, log_rows, cand_rows


# ----------------------------------------------------------------------------------------------------------
# Elevation and wind
# ----------------------------------------------------------------------------------------------------------
def terrain_metrics(grid, bbox, scenes):
    """Mean elevation and terrain sun exposure per square, from the USGS 3DEP bare-earth DEM (30 m; ground only,
    so buildings and tree canopy do not count as hills). Falls back to Copernicus DEM (a surface model) if 3DEP is missing.

    sun_exposure = direct sunlight on the ground surface relative to flat ground (1 = same as flat, 1.05 = 5% more),
    for the sun position of each Landsat acquisition used, averaged over those acquisitions like the heat values are.
    Cast shadows from neighbouring hills are ignored (small effect with a high summer sun)."""
    from scipy.ndimage import gaussian_filter
    cat = retry(lambda: pystac_client.Client.open(STAC, modifier=planetary.sign_inplace))
    items = [i for i in retry(lambda: list(cat.search(collections=['3dep-seamless'], bbox=bbox).items())) if i.properties.get('gsd') == 30]
    source = '3dep-seamless'
    if not items:
        items, source = retry(lambda: list(cat.search(collections=['cop-dem-glo-30'], bbox=bbox).items())), 'cop-dem-glo-30'
    srcs = [rasterio.open(i.assets['data'].href) for i in items]
    try:
        arr, tr = retry(lambda: merge(srcs, bounds=bbox, nodata=np.nan, dtype='float32'))
        crs = srcs[0].crs
    finally:
        for s in srcs:
            s.close()
    z = arr[0].astype(np.float64)
    z[(z < -100) | (z > 9000)] = np.nan
    cells = grid.pixel_cells(tr, crs, z.shape)
    s1, n = grid.sums(cells, z.ravel(), np.isfinite(z).ravel())

    # slope and aspect on a lightly smoothed surface (pixel sizes in metres; x size shrinks with latitude)
    zf = np.where(np.isfinite(z), z, np.nanmean(z))
    lat = tr.f + (np.arange(z.shape[0]) + 0.5) * tr.e
    dy = abs(tr.e) * 110_574.0
    dx = abs(tr.a) * 111_320.0 * np.cos(np.radians(lat))[:, None]
    zf = gaussian_filter(zf, sigma=SUN_SMOOTH_M / dy)
    dz_drow, dz_dcol = np.gradient(zf)
    dz_dn, dz_de = -dz_drow / dy, dz_dcol / dx                  # rows run south
    slope = np.arctan(np.hypot(dz_de, dz_dn))
    aspect = np.arctan2(-dz_de, -dz_dn)                         # direction the slope faces, clockwise from north
    illum = np.zeros_like(zf)
    suns = [(sc['sun_azimuth'], sc['sun_elevation']) for sc in scenes if sc.get('sun_elevation')] or [(120.0, 60.0)]
    for az, el in suns:
        az, el = np.radians(az), np.radians(el)
        cos_i = np.cos(slope) * np.sin(el) + np.sin(slope) * np.cos(el) * np.cos(az - aspect)
        illum += np.clip(cos_i, 0, None) / np.sin(el)
    illum /= len(suns)
    s2, n2 = grid.sums(cells, illum.ravel(), np.isfinite(z).ravel())
    return pd.DataFrame({'elev_mean_m': ratio(s1, n, 3), 'sun_exposure': ratio(s2, n2, 3)}), source


def wind_metrics(grid, wind_url):
    with rasterio.open(wind_url) as r:
        xs, ys = Transformer.from_crs(EQ, r.crs, always_xy=True).transform(grid.cx, grid.cy)
        pad = 0.05 if r.crs.is_geographic else 5000
        win = from_bounds(xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad, r.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, r.width, r.height))
        arr = r.read(1, window=win, masked=True).astype('float64').filled(np.nan)
        rows, cols = (np.asarray(a) for a in rowcol(r.window_transform(win), xs, ys))
    ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
    vals = np.full(grid.ncell, np.nan)
    vals[ok] = arr[rows[ok], cols[ok]]
    vals[(vals <= 0) | (vals > 60)] = np.nan
    return pd.DataFrame({'wind_speed_ms': vals})


# ----------------------------------------------------------------------------------------------------------
# One city, start to finish
# ----------------------------------------------------------------------------------------------------------
def process_city(city, wind_url, threads):
    slug = city['slug']
    t0, times = time.time(), {}
    try:
        poly = city['geometry']
        grid = Grid(poly)
        w, s, e, n = gpd.GeoSeries([poly], crs=EQ).to_crs(4326).total_bounds
        bbox = (float(w - BBOX_MARGIN), float(s - BBOX_MARGIN), float(e + BBOX_MARGIN), float(n + BBOX_MARGIN))
        log(slug, f'{city["name"]}: {grid.ncols} x {grid.nrows} squares, {int(grid.in_city.sum())} inside the city')

        t = time.time(); bld = read_buildings(slug, bbox, threads); B = building_metrics(grid, bld); times['buildings_s'] = round(time.time() - t, 1)
        log(slug, f'buildings: {len(bld):,} in {times["buildings_s"]} s')
        built = grid.in_city & (B.footprint_share.values >= MIN_FOOTPRINT)

        t = time.time(); L, scenes, candidates = landsat_metrics(slug, grid, bbox, built, threads); times['landsat_s'] = round(time.time() - t, 1)
        t = time.time(); Z, dem_source = terrain_metrics(grid, bbox, scenes); times['terrain_s'] = round(time.time() - t, 1)
        t = time.time(); Wd = wind_metrics(grid, wind_url); times['wind_s'] = round(time.time() - t, 1)

        g = pd.DataFrame({'cell_id': np.arange(grid.ncell), 'ix': grid.ix, 'iy': grid.iy, 'cx': grid.cx, 'cy': grid.cy})
        g = pd.concat([g, B, L, Z, Wd], axis=1)[grid.in_city]
        d = OUT / slug
        d.mkdir(parents=True, exist_ok=True)
        g.round(5).to_csv(d / 'grid.csv', index=False)
        times['total_s'] = round(time.time() - t0, 1)
        meta = dict(city=city['name'], slug=slug, geoid=city['GEOID'], population=int(city['population']), bbox=bbox,
                    squares=int(len(g)), built_squares=int(built.sum()), buildings=int(len(bld)), dem=dem_source, scenes=scenes,
                    candidates=candidates, **times)
        json.dump(meta, open(d / 'meta.json', 'w'), indent=1, default=str)
        log(slug, f'done in {times["total_s"]} s ({len(scenes)} acquisitions, {len(g)} squares)')
        return dict(slug=slug, name=city['name'], status='ok', acquisitions=len(scenes), **times)
    except Exception as e:
        log(slug, 'FAILED:', repr(e))
        return dict(slug=slug, name=city['name'], status='failed', error=repr(e), traceback=traceback.format_exc())


# ----------------------------------------------------------------------------------------------------------
# Regression per city and the chart
# ----------------------------------------------------------------------------------------------------------
def fit_city(g, vars_=VARS, keep=None):
    """Within-city standardised OLS of heat on vars_ (HC3 errors). Variables with no variation are left out.
    keep: optional boolean mask of extra rows to keep (used for the flat-ground robustness check)."""
    import statsmodels.api as sm
    d = g[(g.footprint_share >= MIN_FOOTPRINT) & (True if keep is None else keep)]
    use = [v for v in vars_ if d[v].notna().mean() > 0.5 and d[v].std() > 1e-9]
    d = d.dropna(subset=use + ['lst_anom_c'])
    z = (d[use] - d[use].mean()) / d[use].std()
    m = sm.OLS(d.lst_anom_c, sm.add_constant(z)).fit(cov_type='HC3')
    ci = m.conf_int()
    rows = [dict(variable=v, coef_C_per_sd=m.params.get(v, np.nan),
                 low=ci.loc[v, 0] if v in use else np.nan, high=ci.loc[v, 1] if v in use else np.nan,
                 pearson_r=d[v].corr(d.lst_anom_c) if v in use else np.nan) for v in vars_]
    return pd.DataFrame(rows).assign(n=len(d), r2=m.rsquared)


def analyse_and_plot(cities, style='dots', sun=False):
    """Fit every city and draw the chart. sun=True adds terrain sun exposure as a control, writes to separate files
    (coefficients_sun.csv, top50_coefficients_sun*.png) and runs the flat-ground robustness check."""
    VARS_ = VARS + ['sun_exposure'] if sun else VARS
    tag = '_sun' if sun else ''
    rows, base_rows, flat_rows = [], [], []
    for c in cities.itertuples():
        f = OUT / c.slug / 'grid.csv'
        if not f.exists():
            continue
        g = pd.read_csv(f)
        if sun and 'sun_exposure' not in g:
            print(f'{c.slug}: no sun_exposure column (rerun with --force); left out')
            continue
        rows.append(fit_city(g, VARS_).assign(city=c.name, slug=c.slug))
        if sun:
            base_rows.append(fit_city(g, VARS).assign(city=c.name))
            flat_rows.append(fit_city(g, VARS_, keep=(g.sun_exposure - 1).abs() <= FLAT_SUN_TOL).assign(city=c.name))
    if not rows:
        print('No processed cities to plot.')
        return
    coefs = pd.concat(rows, ignore_index=True)
    coefs.to_csv(OUT / f'coefficients{tag}.csv', index=False)
    if sun:
        # How much does the sun control change things, and do results hold on near-flat ground only?
        stat = lambda df, name: df.groupby('variable').coef_C_per_sd.agg(
            **{f'{name}_mean': 'mean', f'{name}_neg': lambda s: int((s < 0).sum()), f'{name}_pos': lambda s: int((s > 0).sum())})
        flat = pd.concat(flat_rows, ignore_index=True)
        rob = pd.concat([stat(pd.concat(base_rows, ignore_index=True), 'no_sun'), stat(coefs, 'with_sun'), stat(flat, 'flat_only')], axis=1)
        rob = rob.reindex(VARS_).assign(flat_only_squares_kept=float(flat.groupby('city').n.first().sum() / coefs.groupby('city').n.first().sum()))
        rob.to_csv(OUT / 'robustness_sun.csv')
        print(f'\nRobustness (mean coefficient across cities; neg/pos = number of cities). flat_only keeps squares whose sun '
              f'exposure is within {FLAT_SUN_TOL:.0%} of flat ground ({rob.flat_only_squares_kept.iloc[0]:.1%} of squares):')
        print(rob.drop(columns='flat_only_squares_kept').round(2).rename(index=LABEL).to_string())
    n_cities = coefs.city.nunique()

    wide = coefs.pivot(index='city', columns='variable', values='coef_C_per_sd')
    fp, ht = wide.get('footprint_share'), wide.get('mean_height_w_m')
    print(f'\n{n_cities} cities fitted. Median R^2 = {coefs.groupby("city").r2.first().median():.2f}')
    if fp is not None and ht is not None:
        print(f'footprint share warms (coef > 0) in {(fp > 0).sum()} of {n_cities}; '
              f'height cools (coef < 0) in {(ht < 0).sum()} of {n_cities}; '
              f'|footprint| > |height| in {(fp.abs() > ht.abs()).sum()} of {n_cities}')
    summ = coefs.groupby('variable').coef_C_per_sd.agg(mean='mean', p10=lambda s: s.quantile(.1), p90=lambda s: s.quantile(.9),
                                                       positive=lambda s: (s > 0).sum(), negative=lambda s: (s < 0).sum(), cities='count')
    print(summ.loc[VARS_].round(2).rename(index=LABEL).to_string())

    # ---- chart -----------------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, INK2, GRID, CITY_DOT = '#191919', '#666666', '#e6e6e6', '#257de0'
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(10, 5.6 * len(VARS_) / 6))
    for k, v in enumerate(VARS_):
        c = coefs[coefs.variable == v].coef_C_per_sd.dropna()
        if c.empty:
            continue
        strip = style == 'strip'           # dots only: make them the main mark
        ax.scatter(c, k + rng.uniform(-0.2, 0.2, len(c)), s=24 if strip else 16, color=CITY_DOT, alpha=0.55 if strip else 0.3,
                   linewidths=0, zorder=5 if style == 'box' else 2, label='One city' if k == 0 else None)
        if strip:
            pass
        elif style == 'box':
            # box = middle 50% of cities, centre line = median, whiskers = furthest city within 1.5 x box length
            ax.boxplot([c], positions=[k], widths=0.5, orientation='horizontal', showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor='#f2f2f2', edgecolor=INK, lw=1.2), medianprops=dict(color=INK, lw=2.5),
                       whiskerprops=dict(color=INK, lw=1.2), capprops=dict(color=INK, lw=1.2), zorder=3)
            if k == 0:   # legend entries for the box parts
                ax.fill_between([], [], color='#f2f2f2', edgecolor=INK, label='Middle 50% of cities (box)')
                ax.plot([], [], color=INK, lw=2.5, label='Median city (line)')
                ax.plot([], [], color=INK, lw=1.2, label='Whiskers: range without outliers')
        else:
            p10, p90, mean = c.quantile(.1), c.quantile(.9), c.mean()
            ax.plot([p10, p90], [k, k], color=INK, lw=2, solid_capstyle='round', zorder=3,
                    label='Middle 80% of cities' if k == 0 else None)
            ax.scatter([mean], [k], s=70, color=INK, edgecolors='white', linewidths=2, zorder=4,
                       label='Average across cities' if k == 0 else None)
        pos, neg = int((c > 0).sum()), int((c < 0).sum())
        txt = f'hotter in {pos} of {len(c)}' if pos >= neg else f'cooler in {neg} of {len(c)}'
        ax.annotate(txt, xy=(1.01, k), xycoords=('axes fraction', 'data'), va='center', fontsize=9, color=INK2)
    ax.axhline(2.5, color=GRID, lw=1, zorder=0)                    # buildings above, other factors below
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    ax.set_yticks(range(len(VARS_)), [LABEL[v] for v in VARS_], color=INK)
    ax.set_ylim(len(VARS_) - 0.5, -0.5)
    ax.grid(axis='x', color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_xlabel('Change in summer surface heat (°C vs city average) for +1 standard deviation,\n'
                  'other factors held constant', color=INK)
    ax.set_title(f'What goes with hotter and cooler neighborhoods in the {n_cities} largest US cities',
                 loc='left', color=INK, fontsize=12, pad=26)
    ax.text(0, 1.02, 'Landsat daytime surface temperature, summers 2020-2024; one regression per city on 250 m squares'
            + ('; each dot is one city' if style == 'strip' else ''), transform=ax.transAxes, color=INK2, fontsize=9)
    if style != 'strip':                   # a single kind of mark needs no legend; the subtitle names it
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=4 if style == 'box' else 3, frameon=False, fontsize=9, labelcolor=INK)
    plt.tight_layout()
    out = FIGURE.with_name(FIGURE.stem + tag + ('' if style == 'dots' else f'_{style}') + '.png')
    plt.savefig(out, dpi=150, facecolor='white', bbox_inches='tight')
    print('saved', out)


# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n', type=int, default=N_CITIES, help='number of largest cities (default 50)')
    ap.add_argument('--cities', help='comma-separated slugs to process (default: all)')
    ap.add_argument('--workers', type=int, default=3, help='cities processed at the same time (default 3)')
    ap.add_argument('--threads', type=int, default=8, help='parallel downloads per city (default 8)')
    ap.add_argument('--force', action='store_true', help='reprocess cities that already have grid.csv')
    ap.add_argument('--style', choices=['dots', 'box', 'strip'], default='dots',
                    help='dots: average + middle 80%% bar (top50_coefficients.png); box: box-and-whisker (top50_coefficients_box.png); strip: city dots only (top50_coefficients_strip.png)')
    ap.add_argument('--sun', action='store_true',
                    help='add terrain sun exposure as a control; writes coefficients_sun.csv, robustness_sun.csv and '
                         'top50_coefficients_sun*.png, leaving the charts without it untouched')
    ap.add_argument('--plot-only', action='store_true', help='skip processing; fit and plot from saved grids')
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    cities = get_cities(a.n)
    cities.drop(columns='geometry').to_csv(OUT / 'cities.csv', index=False)
    print(f'{len(cities)} cities:', ', '.join(cities.name))

    if not a.plot_only:
        todo = cities if not a.cities else cities[cities.slug.isin(a.cities.split(','))]
        if a.cities and len(todo) < len(a.cities.split(',')):
            print('unknown slugs:', set(a.cities.split(',')) - set(todo.slug), '| valid:', ', '.join(cities.slug))
        if not a.force:
            todo = todo[[not (OUT / s / 'grid.csv').exists() for s in todo.slug]]
        print(f'processing {len(todo)} cities with {a.workers} workers x {a.threads} threads')
        wind_url = requests.head(WIND_API, allow_redirects=True, timeout=60).url
        t0, results = time.time(), []
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(process_city, dict(r._asdict()), wind_url, a.threads) for r in todo.itertuples(index=False)]
            for f in as_completed(futs):
                results.append(f.result())
        if results:
            res = pd.DataFrame(results)
            res.to_csv(OUT / 'run_summary.csv', index=False)
            print(f'\nprocessed {len(res)} cities in {(time.time() - t0) / 60:.1f} min; '
                  f'{(res.status == "ok").sum()} ok, {(res.status != "ok").sum()} failed')
            if (res.status != 'ok').any():
                print(res[res.status != 'ok'][['slug', 'error']].to_string(index=False))

    analyse_and_plot(cities, a.style, a.sun)


if __name__ == '__main__':
    main()
