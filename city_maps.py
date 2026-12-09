#!/usr/bin/env python3
"""Draw any set of maps for one city from the 250 m grids made by top50_heat.py.

    python city_maps.py --city los-angeles --maps elevation,greenness,heat
    python city_maps.py --city "San Diego" --maps heat,footprint,height,elevation --cols 2
    python city_maps.py --city tucson --maps footprint,heat --built-only
    python city_maps.py --list                      # cities and map names

Map names (or give any grid.csv column name directly):
  heat         surface heat vs city average (°C)        temp         mean summer surface temperature (°C)
  greenness    NDVI (alias: ndvi)                       footprint    building footprint share
  height       area-weighted mean building height (m)   compactness  building compactness
  volume       volume density (m)                       buildings    number of buildings per square
  elevation    elevation (m)                            sun          terrain sun exposure (1 = flat ground)
  wind         mean wind speed at 10 m (m/s)

A factor that is in the regression has its coefficient (°C per SD) in the panel title.
Output goes to city_maps/<city>_<maps>.png unless --out is given.
"""
import argparse, textwrap
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Same values as top50_heat.py (not imported, so this runs without rasterio etc.)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'top50'
CELL = 250
MIN_FOOTPRINT = 0.02
FIG_DIR = ROOT / 'city_maps'

INK, INK2 = '#191919', '#666666'
GREYS = matplotlib.colors.LinearSegmentedColormap.from_list('g', plt.cm.Greys(np.linspace(0.15, 0.95, 256)))

# name: (grid column, title, colour map, scaling) -- scaling: 'range' = 1st-99th percentile,
# 'zero' = symmetric around 0, 'one' = symmetric around 1
MAPS = {
    'heat':        ('lst_anom_c', 'Surface heat vs city average (°C)', 'RdBu_r', 'zero'),
    'temp':        ('lst_c_mean', 'Mean summer surface temperature (°C)', 'inferno', 'range'),
    'greenness':   ('ndvi_mean', 'Greenness (NDVI)', 'YlGn', 'range'),
    'footprint':   ('footprint_share', 'Building footprint share', 'Oranges', 'range'),
    'height':      ('mean_height_w_m', 'Building height, area-weighted (m)', 'Purples', 'range'),
    'compactness': ('compactness', 'Building compactness', 'BuPu', 'range'),
    'volume':      ('volume_density_m', 'Building volume density (m)', 'Oranges', 'range'),
    'buildings':   ('n_buildings', 'Number of buildings', GREYS, 'range'),
    'elevation':   ('elev_mean_m', 'Elevation (m)', GREYS, 'range'),
    'sun':         ('sun_exposure', 'Sun exposure (1 = flat ground)', 'RdBu_r', 'one'),
    'wind':        ('wind_speed_ms', 'Mean wind speed at 10 m (m/s)', 'Blues', 'range'),
}
ALIASES = {'ndvi': 'greenness', 'elev': 'elevation', 'footprint_share': 'footprint', 'lst': 'heat'}


def resolve_city(arg, cities):
    key = arg.strip().lower().replace(' ', '-')
    hit = cities[(cities.slug == key) | (cities.name.str.lower() == arg.strip().lower())]
    if hit.empty:
        raise SystemExit(f'unknown city {arg!r}. Valid: {", ".join(cities.slug)}')
    return hit.iloc[0]


def resolve_map(name, g):
    name = ALIASES.get(name.strip().lower(), name.strip().lower())
    if name in MAPS:
        return name, *MAPS[name]
    if name in g.columns:   # any other grid column
        return name, name, name, 'viridis', 'range'
    raise SystemExit(f'unknown map {name!r}. Valid: {", ".join(MAPS)} or a grid column: {", ".join(g.columns)}')


def grid_image(g, col):
    img = np.full((g.iy.max() - g.iy.min() + 1, g.ix.max() - g.ix.min() + 1), np.nan)
    img[g.iy - g.iy.min(), g.ix - g.ix.min()] = g[col]
    extent = [(g.cx.min() - CELL / 2) / 1000, (g.cx.max() + CELL / 2) / 1000,
              (g.cy.min() - CELL / 2) / 1000, (g.cy.max() + CELL / 2) / 1000]
    return img, extent


def color_limits(v, scaling):
    v = v.dropna()
    if scaling == 'zero':
        lim = np.percentile(np.abs(v), 98); return -lim, lim
    if scaling == 'one':
        lim = max(0.02, np.percentile(np.abs(v - 1), 99)); return 1 - lim, 1 + lim
    return tuple(np.percentile(v, [1, 99]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--city', help='city slug or name, e.g. los-angeles or "Los Angeles"')
    ap.add_argument('--maps', default='heat,greenness,footprint,elevation', help='comma-separated map names (default: %(default)s)')
    ap.add_argument('--cols', type=int, help='panels per row (default: all in one row, up to 3)')
    ap.add_argument('--built-only', action='store_true',
                    help=f'show only squares used in the regression (footprint >= {MIN_FOOTPRINT:.0%}'.replace('%', '%%') + ')')
    ap.add_argument('--sun', action='store_true', help='show coefficients from the model with the sun-exposure control')
    ap.add_argument('--out', help='output file (default: city_maps/<city>_<maps>.png)')
    ap.add_argument('--list', action='store_true', help='list cities and map names, then exit')
    a = ap.parse_args()

    cities = pd.read_csv(OUT / 'cities.csv')
    if a.list:
        print('cities:', ', '.join(cities.slug)); print('maps:  ', ', '.join(MAPS)); return
    if not a.city:
        ap.error('--city is required (or use --list)')
    city = resolve_city(a.city, cities)
    g = pd.read_csv(OUT / city.slug / 'grid.csv')
    panels = [resolve_map(m, g) for m in a.maps.split(',') if m.strip()]

    coef_file = OUT / ('coefficients_sun.csv' if a.sun else 'coefficients.csv')
    coefs = pd.read_csv(coef_file) if coef_file.exists() else pd.DataFrame(columns=['slug', 'variable', 'coef_C_per_sd'])
    coefs = coefs[coefs.slug == city.slug].set_index('variable').coef_C_per_sd

    built = g[g.footprint_share >= MIN_FOOTPRINT]
    shown = built if a.built_only else g
    bx, by = built.cx / 1000, built.cy / 1000   # zoom to the built-up area (skips far-off islands etc.)
    xlim = (bx.quantile(.005) - 1, bx.quantile(.995) + 1); ylim = (by.quantile(.005) - 1, by.quantile(.995) + 1)
    aspect = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])

    n = len(panels); cols = a.cols or min(n, 3); rows = -(-n // cols)
    h = 5.0
    fig, axs = plt.subplots(rows, cols, figsize=(cols * ((h - 0.8) * aspect + 1.3), rows * h + 0.6),
                            squeeze=False, layout='constrained')
    for ax, (name, col, title, cmap, scaling) in zip(axs.flat, panels):
        if shown[col].notna().sum() == 0:
            ax.text(0.5, 0.5, f'no {col} data', ha='center', transform=ax.transAxes, color=INK2)
        else:
            lo, hi = color_limits(shown[col], scaling)
            img, extent = grid_image(shown, col)
            im = ax.imshow(img, origin='lower', extent=extent, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            cb = fig.colorbar(im, ax=ax, shrink=0.8)
            cb.ax.tick_params(labelsize=8, colors=INK2); cb.outline.set_visible(False)
        if col in coefs.index and pd.notna(coefs[col]):
            title += f'\ncoefficient {coefs[col]:+.2f} °C per SD'
        ax.set_title(title, fontsize=10, color=INK, loc='left')
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in axs.flat[n:]:
        ax.set_visible(False)

    fig.suptitle(city['name'], fontsize=13, color=INK, x=0.01, ha='left')
    note = 'North is up; 250 m squares. '
    note += (f'Only squares with ≥{MIN_FOOTPRINT:.0%} building footprint shown (those used in the regression).' if a.built_only
             else f'The regression uses only squares with ≥{MIN_FOOTPRINT:.0%} building footprint.')
    note += ' Heat is Landsat summer surface temperature, ~10:30 a.m.'
    if a.sun:
        note += ' Coefficients from the model with sun exposure as a control.'
    width_chars = int(fig.get_figwidth() * 72 / 8 * 1.9)   # ~characters of 8 pt text that fit across the figure
    fig.supxlabel(textwrap.fill(note, width_chars), fontsize=8, color=INK2, x=0.01, ha='left')

    out = Path(a.out) if a.out else FIG_DIR / f'{city.slug}_{"-".join(p[0] for p in panels)}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=130, facecolor='white'); plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    main()
