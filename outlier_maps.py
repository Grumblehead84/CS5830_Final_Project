#!/usr/bin/env python3
"""Maps for the outlier cities in the 50-city coefficient chart (made by top50_heat.py).

Each figure shows one factor for one city next to that city's summer surface heat, so you can see why the
city's coefficient sits where it does. Outliers are cities beyond 1.5 x IQR (the box-plot whiskers); for
greenness, which has none, the two strongest and two weakest cities are drawn instead.

    python outlier_maps.py          # writes PNGs to outlier_maps/
"""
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
FIG_DIR = ROOT / 'outlier_maps'

INK, INK2 = '#191919', '#666666'
GREYS = matplotlib.colors.LinearSegmentedColormap.from_list('g', plt.cm.Greys(np.linspace(0.15, 0.95, 256)))
FACTORS = {  # coefficient-file variable, grid column, label, colour map, file prefix
    'greenness': ('ndvi_mean', 'ndvi_mean', 'Greenness (NDVI)', 'YlGn', 'greenness'),
    'footprint': ('footprint_share', 'footprint_share', 'Building footprint share', 'Oranges', 'footprint-share'),
    'elevation': ('elev_mean_m', 'elev_mean_m', 'Elevation (m)', GREYS, 'elevation'),
}
MAPS = [  # factor, city slug, file-name tag
    ('greenness', 'atlanta', 'strongest-cooling-1'),
    ('greenness', 'portland', 'strongest-cooling-2'),
    ('greenness', 'tucson', 'weakest-cooling-1'),
    ('greenness', 'san-jose', 'weakest-cooling-2'),
    ('footprint', 'tucson', 'low-outlier'),
    ('elevation', 'las-vegas', 'low-outlier'),
    ('elevation', 'san-antonio', 'low-outlier'),
    ('elevation', 'los-angeles', 'high-outlier'),
    ('elevation', 'san-diego', 'high-outlier'),
]


def grid_image(g, col):
    img = np.full((g.iy.max() - g.iy.min() + 1, g.ix.max() - g.ix.min() + 1), np.nan)
    img[g.iy - g.iy.min(), g.ix - g.ix.min()] = g[col]
    extent = [(g.cx.min() - CELL / 2) / 1000, (g.cx.max() + CELL / 2) / 1000,
              (g.cy.min() - CELL / 2) / 1000, (g.cy.max() + CELL / 2) / 1000]
    return img, extent


def main():
    FIG_DIR.mkdir(exist_ok=True)
    coefs = pd.read_csv(OUT / 'coefficients.csv')
    for factor, slug, tag in MAPS:
        var, col, label, cmap, prefix = FACTORS[factor]
        s = coefs[coefs.variable == var].set_index('slug').coef_C_per_sd
        row = coefs[(coefs.variable == var) & (coefs.slug == slug)].iloc[0]
        rank = int((s < row.coef_C_per_sd).sum()) + 1
        g = pd.read_csv(OUT / slug / 'grid.csv')
        built = g[g.footprint_share >= MIN_FOOTPRINT].dropna(subset=[col, 'lst_anom_c'])

        lo, hi = np.nanpercentile(g[col], [1, 99])
        heat_lim = np.nanpercentile(np.abs(g.lst_anom_c), 98)
        bx, by = built.cx / 1000, built.cy / 1000   # zoom to the built-up area
        xlim = (bx.quantile(.005) - 1, bx.quantile(.995) + 1); ylim = (by.quantile(.005) - 1, by.quantile(.995) + 1)
        aspect = (xlim[1] - xlim[0]) / (ylim[1] - ylim[0])
        h = 6.5
        fig, axs = plt.subplots(1, 2, figsize=(2 * (h - 1) * aspect + 3, h), layout='constrained')
        for ax, (c, title, cm, vmin, vmax) in zip(axs, [(col, label, cmap, lo, hi),
                                                        ('lst_anom_c', 'Surface heat vs city average (°C)', 'RdBu_r', -heat_lim, heat_lim)]):
            img, extent = grid_image(g, c)
            im = ax.imshow(img, origin='lower', extent=extent, cmap=cm, vmin=vmin, vmax=vmax, interpolation='nearest')
            cb = fig.colorbar(im, ax=ax, shrink=0.8)
            cb.ax.tick_params(labelsize=8, colors=INK2); cb.outline.set_visible(False)
            ax.set_title(title, fontsize=11, color=INK, loc='left')
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig.suptitle(f'{row.city}: {label.split(" (")[0].lower()} coefficient {row.coef_C_per_sd:+.2f} °C per SD '
                     f'(rank {rank} of {len(s)}, lowest = 1; 50-city median {s.median():+.2f})',
                     fontsize=12, color=INK, x=0.01, ha='left')
        fig.text(0.01, 0.005, f'North is up; 250 m squares. The regression uses only squares with ≥{MIN_FOOTPRINT:.0%} building '
                    f'footprint (n = {int(row.n):,}); Landsat summer surface temperature, ~10:30 a.m.',
                 fontsize=8, color=INK2, va='bottom')
        fig.get_layout_engine().set(h_pad=0.3)
        out = FIG_DIR / f'{prefix}_{tag}_{slug}.png'
        plt.savefig(out, dpi=130, facecolor='white'); plt.close(fig)
        print('saved', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
