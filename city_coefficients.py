#!/usr/bin/env python3
"""Coefficient chart for one city, from the regressions saved by top50_heat.py.

Big dot = the city's coefficient (°C per +1 SD within the city, other factors held fixed); bar = its 95% confidence
interval. With --context, faint grey dots show the other cities.

    python city_coefficients.py --city chicago
    python city_coefficients.py --city "Los Angeles" --sun        # model with terrain sun exposure as a control
    python city_coefficients.py --city houston --context

Output: city_coefficients/<city>_coefficients[_sun].png unless --out is given.
"""
import argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Same values as top50_heat.py (not imported, so this runs without rasterio etc.)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'top50'
FIG_DIR = ROOT / 'city_coefficients'
VARS = ['footprint_share', 'mean_height_w_m', 'compactness', 'ndvi_mean', 'wind_speed_ms', 'elev_mean_m']
LABEL = {'footprint_share': 'Building footprint share', 'mean_height_w_m': 'Mean building height (m)',
         'compactness': 'Building compactness (1 = round)', 'ndvi_mean': 'Greenness (NDVI)',
         'wind_speed_ms': 'Wind speed (m/s)', 'elev_mean_m': 'Elevation (m)',
         'sun_exposure': 'Sun exposure from terrain (1 = flat)'}
INK, INK2, GRID, HOT, COOL, OTHER = '#191919', '#666666', '#e6e6e6', '#c8423b', '#2b6cb0', '#b3b3b3'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--city', required=True, help='city slug or name, e.g. chicago or "Los Angeles"')
    ap.add_argument('--sun', action='store_true', help='use the model with sun exposure as a control')
    ap.add_argument('--context', action='store_true', help='also show the other cities as faint grey dots')
    ap.add_argument('--out', help='output file')
    a = ap.parse_args()

    coefs = pd.read_csv(OUT / ('coefficients_sun.csv' if a.sun else 'coefficients.csv'))
    key = a.city.strip().lower()
    hit = coefs[(coefs.slug == key.replace(' ', '-')) | (coefs.city.str.lower() == key)]
    if hit.empty:
        raise SystemExit(f'unknown city {a.city!r}. Valid: {", ".join(coefs.slug.unique())}')
    slug, name = hit.slug.iloc[0], hit.city.iloc[0]
    vars_ = VARS + (['sun_exposure'] if a.sun else [])
    me = hit.set_index('variable').loc[vars_]
    n_cities = coefs.city.nunique()

    fig, ax = plt.subplots(figsize=(10, 0.75 * len(vars_) + 1.8))
    rng = np.random.default_rng(0)
    for k, v in enumerate(vars_):
        others = coefs[(coefs.variable == v) & (coefs.slug != slug)].coef_C_per_sd.dropna()
        if a.context:
            ax.scatter(others, k + rng.uniform(-0.18, 0.18, len(others)), s=14, color=OTHER, alpha=0.5, linewidths=0,
                       zorder=2, label=f'Other cities ({n_cities - 1})' if k == 0 else None)
        r = me.loc[v]
        color = HOT if r.coef_C_per_sd > 0 else COOL
        ax.plot([r.low, r.high], [k, k], color=color, lw=3, solid_capstyle='round', zorder=3,
                label='95% confidence interval' if k == 0 else None)
        ax.scatter([r.coef_C_per_sd], [k], s=90, color=color, edgecolors='white', linewidths=2, zorder=4,
                   label=name if k == 0 else None)
        rank = int((others < r.coef_C_per_sd).sum()) + 1
        ax.annotate(f'{r.coef_C_per_sd:+.2f} °C  [{r.low:+.2f}, {r.high:+.2f}]   rank {rank} of {len(others) + 1}', xy=(1.01, k),
                    xycoords=('axes fraction', 'data'), va='center', fontsize=9, color=INK2)

    ax.axhline(2.5, color=GRID, lw=1, zorder=0)        # buildings above, other factors below
    ax.axvline(0, color=INK2, lw=0.8, zorder=1)
    ax.set_yticks(range(len(vars_)), [LABEL[v] for v in vars_], color=INK)
    ax.set_ylim(len(vars_) - 0.5, -0.5)
    ax.grid(axis='x', color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_xlabel('Change in summer surface heat (°C vs city average) for +1 standard deviation,\n'
                  'other factors held constant', color=INK)
    ax.set_title(f'What goes with hotter and cooler neighborhoods in {name}', loc='left', color=INK, fontsize=12, pad=38)
    ax.text(0, 1.015, f'Landsat daytime surface temperature, summers 2020-2024; one regression on {int(me.n.iloc[0]):,} '
            f'250 m squares, R² = {me.r2.iloc[0]:.2f}' + ('; terrain sun exposure as a control' if a.sun else '')
            + '.\nRight: coefficient [95% confidence interval]; rank among cities, 1 = most cooling.', transform=ax.transAxes, color=INK2, fontsize=9)
    plt.tight_layout()
    ax_h = ax.get_position().height * fig.get_figheight()       # keep the legend a fixed distance below the axis label
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.85 / ax_h), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    out = Path(a.out) if a.out else FIG_DIR / f'{slug}_coefficients{"_sun" if a.sun else ""}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, facecolor='white', bbox_inches='tight')
    print('saved', out)


if __name__ == '__main__':
    main()
