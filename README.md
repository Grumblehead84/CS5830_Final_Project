## Notes
- Building density histogram and t-test was not a good fit because the temperature of each cell is highly dependent on the temperature of its surrounding cells.

## Other Studies
- Satellite temp overestimates air temp. CUHI versus SUHI [1]
    - Satellites produce a sixfold overestimate of UHI relative to station measurements (during daytime in heatwave)
- Tree Canopy is the best supported tool
    - Lawns and other green space without trees cooled two to four times less [2]
    - In a study of 3,519 cities, the city-versus-countryside surface temperature gap rises roughly linearly with rainfall at low values but levels off above about 1,500 mm/yr [3]

## How the downloads were sped up

The original notebooks (`download_data.ipynb` → `process_data.ipynb`) took about 2 minutes of Landsat reads and 45 s / 5+ GB of building downloads per city, which was too slow for 50 cities. `top50_heat.py` now does a city in about 30–70 s, and all 50 in about 7 minutes. The gains come from reading only the bytes each city needs, and reading them in parallel.

**Buildings: GeoParquet instead of GeoJSON.**
- The notebooks used the Global Building Atlas [4] GeoJSON from Hugging Face. GeoJSON has no spatial index, so every city needed its whole 5°×5° tile, plus a separate 0.5–0.9 GB height file, followed by minutes of text scanning. Chicago alone was 6.2 GB.
- The script reads the same data as GeoParquet from Source Cooperative. Each Parquet file is split into row groups of about 16k buildings, each covering roughly a 0.25° patch, and the file metadata stores the min/max of every building's bounding box per row group.
- The script reads only that metadata first, keeps the row groups whose bounding box overlaps the city, and downloads just those. Heights are a column in the same file.
- Chicago went from 6.2 GB in 45 s to about 123 MB in about 3 s, with the same buildings (1,308,681 vs 1,308,216).

**Landsat: windowed, parallel reads of cloud-optimised GeoTIFFs.**
- The Landsat files on Microsoft Planetary Computer are cloud-optimised GeoTIFFs (COGs), so a program can fetch only the pixels inside the city's bounding box with HTTP range requests rather than the whole scene. Nothing is written to disk; each band is reduced straight to per-square sums.
- GDAL is set up for remote reads: it doesn't list directories on open, merges adjacent byte ranges into one request, uses HTTP/2 multiplexing, caches what it has read, and retries failed requests.
- Scenes are read in parallel threads (`--threads`, default 8) instead of one after another: about 1.6 s per scene instead of 7.4 s.
- Cheap checks run before expensive reads. Acquisitions whose scene outline can't cover 80% of the city's built-up squares are dropped without downloading anything. Then only the small cloud-mask band (`qa_pixel`) is read for the remaining candidates, and the temperature, red and near-infrared bands are read only for the 3 clearest acquisitions per summer.
- Every scene in the same map projection is read at the same fixed window size, so the mapping from pixels to 250 m squares is computed once and reused.

**Cities in parallel.** Several cities are processed at once in separate processes (`--workers`, default 3), each with its own download threads. Cities that already have a `grid.csv` are skipped unless `--force` is given.

**Other sources.** City boundaries come from one national Census file instead of one file per state, and the wind data is also a COG, so only the city's window is read.

## How sun exposure is calculated

Landsat passes over at about 10:30 a.m., when the summer sun is in the south-east (azimuth 92–153°, elevation 48–69° across the 580 acquisitions used). Slopes facing the sun get more energy per square metre than flat ground, and slopes facing away get less, so hilly terrain can make some squares look hotter for reasons unrelated to buildings or greenery. `sun_exposure` measures this so it can be used as a control (`--sun`).

1. **Elevation:** USGS 3DEP bare-earth elevation at 30 m [5], with Copernicus DEM as a fallback. A bare-earth model is used because a surface model like Copernicus includes rooftops and tree canopy, which made flat Houston show a median "slope" of 2.5° and made downtowns look like hills.
2. **Smoothing:** the elevation is smoothed with a 60 m Gaussian filter (`SUN_SMOOTH_M`) to remove pixel-level noise before slopes are measured.
3. **Slope and aspect:** from the elevation gradient, with pixel sizes converted to metres (the east–west pixel size shrinks with latitude). Slope is how steep the ground is; aspect is the compass direction it faces.
4. **Sunlight on the slope:** for each Landsat acquisition actually used for that city, the sun's azimuth `az` and elevation `el` are taken from the scene metadata. The light falling on a slope, relative to flat ground, is

   ```
   illum = max(0, cos(slope)·sin(el) + sin(slope)·cos(el)·cos(az − aspect)) / sin(el)
   ```

   The numerator is the cosine of the angle between the sun and the ground's surface normal (the standard hillshade formula); dividing by `sin(el)` (the flat-ground value) makes 1 mean "same sunlight as flat ground". Values above 1 are slopes facing the sun, below 1 are slopes facing away, and 0 is ground in its own shadow.
5. **Averaging:** `illum` is averaged over all acquisitions used for the city, then averaged over the pixels in each 250 m square.

Shadows cast by neighbouring hills or buildings are not modelled.

**Checking it.** `sun_exposure_maps.py` makes `sun_exposure_check.png`, which maps elevation, sun exposure and heat for four cities. In Seattle, Queen Anne Hill's south face is high and its north face low; in San Francisco, the east and south-east faces around Twin Peaks are high; in Los Angeles, the Santa Monica Mountains' ridges are striped high and low; and flat Houston stays between 0.97 and 1.01. Across built-up squares the spread is about 3% in San Francisco and Seattle, 2% in Los Angeles and 0.1% in Houston, so the size of its coefficient shouldn't be compared across cities.

## References

1. Venter, Z. S., Chakraborty, T., & Lee, X. (2021). Crowdsourced air temperatures contrast satellite measures of the urban heat island and its mechanisms. *Science Advances*, 7(22).
2. Schwaab, J., Meier, R., Mussetti, G., Seneviratne, S., Bürgi, C., & Davin, E. L. (2021). The role of urban trees in reducing land surface temperatures in European cities. *Nature Communications*, 12, 6763.
3. Manoli, G., Fatichi, S., Schläpfer, M., Yu, K., Crowther, T. W., Meili, N., Burlando, P., Katul, G. G., & Bou-Zeid, E. (2019). Magnitude of urban heat islands largely explained by climate and population. *Nature*, 573, 55–60.
4. Zhu, X. X., et al. (2025). Global Building Atlas. *Earth System Science Data*, 17, 6647. doi:10.5194/essd-17-6647-2025. Data: doi:10.14459/2025mp1782307. Parquet version hosted on Source Cooperative (`tge-labs/globalbuildingatlas-lod1`).
5. U.S. Geological Survey. 3D Elevation Program (3DEP) seamless DEM, accessed through Microsoft Planetary Computer (`3dep-seamless`).
