#!/usr/bin/env python3
"""Sanity-check maps for the terrain sun-exposure variable made by top50_heat.py.

For each city: elevation, sun exposure (1 = same sunlight as flat ground) and summer surface heat, side by side.
If the calculation is right, slopes facing the morning sun (south-east) should be red in the middle map, slopes
facing away (north-west) blue, flat land pale; and in hilly cities the red slopes should tend to look warmer on
the heat map.

    python sun_exposure_maps.py                                   # default cities
    python sun_exposure_maps.py --cities san-francisco,seattle
"""
import argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pyproj import Transformer
from top50_heat import OUT, ROOT, EQ, MIN_FOOTPRINT, CELL

LANDMARKS = {   # a well-known hill per city, to check the maps against what you know (lat, lon)
    'san-francisco': ('Twin Peaks', 37.7544, -122.4477),
    'seattle': ('Queen Anne Hill', 47.6370, -122.3570),
    'los-angeles': ('Hollywood Sign', 34.1341, -118.3215),
    'oakland': ('Oakland Hills', 37.8090, -122.1900),
}
INK, INK2 = '#191919', '#666666'
# grey scale that starts at light grey, so the lowest ground is not the same white as the background
ELEV_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list('elev', plt.cm.Greys(np.linspace(0.15, 0.95, 256)))


def grid_image(g, col):
    img = np.full((g.iy.max() - g.iy.min() + 1, g.ix.max() - g.ix.min() + 1), np.nan)
    img[g.iy - g.iy.min(), g.ix - g.ix.min()] = g[col]
    extent = [(g.cx.min() - CELL / 2) / 1000, (g.cx.max() + CELL / 2) / 1000,
              (g.cy.min() - CELL / 2) / 1000, (g.cy.max() + CELL / 2) / 1000]
    return img, extent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cities', default='san-francisco,seattle,los-angeles,houston')
    slugs = ap.parse_args().cities.split(',')
    to_eq = Transformer.from_crs('EPSG:4326', EQ, always_xy=True)
    cities = pd.read_csv(OUT / 'cities.csv').set_index('slug')

    fig, axs = plt.subplots(len(slugs), 3, figsize=(15, 4.6 * len(slugs)), squeeze=False)
    for r, slug in enumerate(slugs):
        g = pd.read_csv(OUT / slug / 'grid.csv')
        if 'sun_exposure' not in g:
            raise SystemExit(f'{slug}: no sun_exposure column; rerun  python top50_heat.py --cities {slug} --force')
        name = cities.loc[slug, 'name']
        built = g[g.footprint_share >= MIN_FOOTPRINT].dropna(subset=['sun_exposure', 'lst_anom_c'])
        rho = built.sun_exposure.corr(built.lst_anom_c, method='spearman')
        sd = 100 * built.sun_exposure.std()
        print(f'{name}: sun exposure SD {sd:.1f}% across built squares, range {built.sun_exposure.min():.2f}-{built.sun_exposure.max():.2f}; '
              f'rank correlation with heat = {rho:+.2f}')

        sun_lim = max(0.02, np.nanpercentile(np.abs(g.sun_exposure - 1), 99))
        heat_lim = np.nanpercentile(np.abs(g.lst_anom_c), 98)
        elev_lo, elev_hi = np.nanpercentile(g.elev_mean_m, [1, 99])
        panels = [('elev_mean_m', 'Elevation (m)', ELEV_CMAP, elev_lo, elev_hi),
                  ('sun_exposure', 'Sun exposure (1 = flat ground)', 'RdBu_r', 1 - sun_lim, 1 + sun_lim),
                  ('lst_anom_c', 'Surface heat vs city average (°C)', 'RdBu_r', -heat_lim, heat_lim)]
        for c, (col, title, cmap, lo, hi) in enumerate(panels):
            ax = axs[r, c]
            img, extent = grid_image(g, col)
            im = ax.imshow(img, origin='lower', extent=extent, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            cb = fig.colorbar(im, ax=ax, shrink=0.75)
            cb.ax.tick_params(labelsize=8, colors=INK2); cb.outline.set_visible(False)
            ax.set_title(f'{name}: {title}', fontsize=10, color=INK, loc='left')
            ax.set_xticks([]); ax.set_yticks([])
            # zoom to where the buildings are (some boundaries include far-off islands, e.g. San Francisco's Farallones)
            bx, by = built.cx / 1000, built.cy / 1000
            ax.set_xlim(bx.quantile(.005) - 1, bx.quantile(.995) + 1); ax.set_ylim(by.quantile(.005) - 1, by.quantile(.995) + 1)
            for s in ax.spines.values():
                s.set_visible(False)
            if slug in LANDMARKS:
                label, lat, lon = LANDMARKS[slug]
                x, y = to_eq.transform(lon, lat)
                ax.plot(x / 1000, y / 1000, marker='o', ms=7, mfc='none', mec=INK, mew=1.5)
                ax.annotate(label, (x / 1000, y / 1000), xytext=(6, 6), textcoords='offset points', fontsize=8, color=INK)
        axs[r, 0].text(0, -0.04, 'north is up; 250 m squares', transform=axs[r, 0].transAxes, fontsize=8, color=INK2, va='top')
    fig.suptitle('Terrain sun-exposure check: at the ~10:30 Landsat overpass the sun is in the south-east, so slopes facing '
                 'south-east should be red and slopes facing north-west blue', fontsize=11, color=INK, x=0.01, ha='left')
    plt.tight_layout(rect=(0, 0, 1, 0.985))
    out = ROOT / 'sun_exposure_check.png'
    plt.savefig(out, dpi=130, facecolor='white')
    print('saved', out)


if __name__ == '__main__':
    main()
