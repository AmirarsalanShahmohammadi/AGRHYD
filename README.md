# AGRHYD
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25539979.svg)](https://doi.org/10.5281/zenodo.25539979)

**AGRHYD** is a spatially distributed agro-hydrological model that simulates the daily soil water balance of agricultural land, crop evapotranspiration, crop water stress and irrigation requirements on a regular grid. It is built on the FAO-56 crop coefficient approach and supports both the single and the dual crop coefficient method.

For a full description of the model, see 
Shahmohammadi, A., & Tamea, S. (2026). A two-soil-layer agro-hydrological model for irrigation requirements: Evaluation and trends in the Po River basin. Agricultural Water Management, 338, 110887. https://doi.org/10.1016/j.agwat.2026.110887


---

## Features

- Reference evapotranspiration (ET0) with Hargreaves-Samani (default) or FAO-56 Penman-Monteith
- Single Kc or dual Kc (basal Kcb + soil evaporation) water balance
- Rainfed or irrigated simulations
- Rainfall interception
- Seasonal and perennial crops (all crop types except rice in this version), with crop parameters defined per zone
- Batch runs over several year chunks and scenarios from a single runner script

---

## Installation

Requires Python 3.12.

```bash
git clone https://github.com/AmirarsalanShahmohammadi/AGRHYD.git
cd AGRHYD
pip install -r requirements.txt
```

---

## Quick start

The repository includes example input data (see [Example data](#example-data)), so the model can be run right after installation.

1. Create your configuration file from the template:
   ```bash
   copy config_template.json config.json      # Windows
   cp config_template.json config.json        # Linux / macOS
   ```
2. Run the three steps in this order:
   ```bash
   python run_year_chunks.py --step ratoa     # extraterrestrial radiation (once)
   python run_year_chunks.py --step et0       # reference evapotranspiration
   python run_year_chunks.py --step main      # water balance
   ```
3. Results are written to `output/`, and a log file for each run to `run_logs/`.

`python run_year_chunks.py --help` lists the available steps.

---

## Scripts

| Script | Description |
|---|---|
| `run_year_chunks.py` | Runner. Runs one step (`ratoa`, `et0` or `main`) for each scenario and year chunk, each in a fresh Python process with its own log file. |
| `AGRHYD_RaTOA.py` | Step `ratoa`. Computes daily extraterrestrial radiation at the top of the atmosphere (FAO-56) for every grid cell, for leap and non-leap years. Needed for Hargreaves-Samani ET0. |
| `AGRHYD_ET0.py` | Step `et0`. Computes daily reference evapotranspiration with Hargreaves-Samani or Penman-Monteith. |
| `AGRHYD_main_zonal_based.py` | Step `main`. Runs the daily soil water balance for each crop and writes the selected outputs. |
| `agrhyd_crop.py` | Builds the daily crop coefficient, LAI, fraction of cover and rooting depth curves from the crop parameter file and the crop zone raster. |
| `agrhyd_functions.py` | Shared functions (file reading, radiation, ET0, NetCDF output). |
| `config_handler.py` | Reads the settings and paths from `config.json`. |
| `output_handler.py` | Writes the selected output variables to NetCDF files. |

---

## Input data

To apply AGRHYD to another area, prepare your own input data with the same structure, file naming and units as the example data in `data/input/`, including the soil hydraulic properties, and set the paths in `config.json`.

All gridded inputs must be NetCDF files on the **same regular latitude/longitude grid (EPSG:4326)** with 1-D `lat`/`lon` coordinates. Data on a rotated-pole grid must be regridded first (e.g. with CDO or xESMF).

| Input | Folder (default) | Notes |
|---|---|---|
| Daily precipitation [mm/day] | `data/input/precipitation` | one file per year, year in the file name |
| Daily Tmax, Tmin, Tmean [°C] | `data/input/temperature/tmax`, `tmin`, `tmean` | one file per year, year in the file name |
| Soil hydraulic properties [m³/m³] | `data/input/soil/` | see [Soil files](#soil-files) |
| Crop parameters | `data/input/crops/kc_local/kc_{crop}.csv` | one CSV per crop, one row per zone; see [Crop parameter file](#crop-parameter-file) |
| Crop zones | `data/input/crops/kc_local_rasters/province.tif` | raster of zone codes matching `idx_kc_value` in the crop CSV |

### ET0 method

By default ET0 is computed with **Hargreaves-Samani** (`"ET0_method": "HRG"`), which needs only temperature and the extraterrestrial radiation from step `ratoa`. To use **FAO-56 Penman-Monteith** (`"ET0_method": "PM"`), provide daily dew point temperature, wind speed at 2 m, net radiation and a DEM, and set their paths in `config.json`. Step `ratoa` is then not needed.

### Soil files

Soil files are found by name. Each name starts with the `project` value from `config.json`:

- **Single Kc** (`kc_calc = 1`): `{project}_tetfc_profile_average.nc`, and the same for `tetcrt`, `tetwp` and `tetsat`
- **Dual Kc** (`kc_calc = 2`): `{project}_tetfc_topsoil_05cm.nc` and `{project}_tetfc_subsoil_below05cm.nc`, and the same for `tetcrt`, `tetwp` and `tetsat`; plus `{project}_sand_content%_0-05cm.nc` and `{project}_clay_content%_0-05cm.nc` [%]

`tetfc`, `tetcrt`, `tetwp` and `tetsat` are the water contents at field capacity, critical point, wilting point and saturation. Each property goes in its own folder (`dir_tetfc`, `dir_tetcrt`, … in `config.json`).

### Crop parameter file

Each row of `kc_{crop}.csv` gives the crop parameters for one zone. Maize is provided as an example; other crops use the same format.

| Columns | Description |
|---|---|
| `idx_kc_value` | zone code, matching the values in the crop zone raster |
| `type` | `S` seasonal, `P` perennial (e.g. vine), `PE` perennial evergreen (e.g. olive) |
| `t1`–`t5` | day of year of the stage boundaries (season start, end of initial, development, mid and late stage) |
| `l1`–`l4` | length of the four growth stages [days] |
| `kc_1`–`kc_3` | single Kc: initial, mid, end. `kc_2` is also used as Kc max in dual Kc |
| `kcb_1`–`kcb_3` | basal Kcb (dual Kc): initial, mid, end |
| `LAI_1`–`LAI_3` | leaf area index: initial, mid, end |
| `FC_1`–`FC_3` | fraction of cover: initial, mid, end |
| `DF` | depletion fraction |
| `RD1`, `RD2` | maximum root depth for irrigated and rainfed runs [m] |
| `kcb_dorm`, `LAI_dorm`, `FC_dorm` | optional: dormancy values for perennial crops (default 0) |

The columns `d1`–`d4`, `total_days` and `LGP` in the example file are for reference only and are not used by the model.

---

## Configuration

`config.json` holds the input and output paths and the model settings:

| Key | Values |
|---|---|
| `years_range` | first and last year (set automatically by the runner) |
| `datasource` | name of the climate dataset, used in output file names |
| `project` | project name, used as prefix of the soil files |
| `ET0_method` | `"HRG"` Hargreaves-Samani (default), `"PM"` Penman-Monteith |
| `crop` | list of crops, e.g. `["maize"]` (each needs `kc_{crop}.csv`) |
| `kc_calc` | `1` single Kc, `2` dual Kc |
| `irri` | `1` rainfed, `2` irrigated |
| `interception` | `0` off, `1` on |
| `return_2_dorm` | `true` / `false`: perennial crops return to dormancy after the season |
| `outputs.save_variables` | `true` / `false` for each output variable |

---

## Running scenarios

The top of `run_year_chunks.py` defines:

- **`YEAR_CHUNKS`**: the years to run, e.g. `(2019, 2019)`, `(2020, 2020)`. Use year-by-year chunks to keep memory use low for large datasets, and a range such as `(2018, 2022)` for crops whose growing season crosses into the next year (e.g. winter wheat).
- **`SCENARIOS`**: each scenario overrides only the settings and paths it lists; everything else comes from `config.json`. Each scenario needs a unique `name` and a `RUN_TYPE` label.
- **`ON_FAILURE`**: `"ask"`, `"continue"` or `"stop"` when a run fails.

Note: the runner writes each scenario's settings into `config.json` before each run, so after a run `config.json` holds the settings of the last scenario.

---

## Outputs

Outputs are written as yearly NetCDF files per crop to the folders set under `paths.model_outputs` in `config.json`. Which variables are saved is set in `outputs.save_variables`:

| Variable | Description | Units | Available for |
|---|---|---|---|
| `ET` | Actual evapotranspiration | mm/day | all |
| `ks_daily` | Water stress coefficient | – | all |
| `deficit` | Root zone water deficit | mm | all |
| `percolation` | Deep percolation | mm/day | all |
| `p_season` | Effective precipitation | mm/day | all |
| `final_wc_sub` | Root zone available water content | m³/m³ | all |
| `total_sm_sub` | Root zone total soil moisture | m³/m³ | all |
| `kc_values` | Crop coefficient | – | all |
| `E_bare` | Soil evaporation | mm/day | dual Kc |
| `Tr` | Transpiration | mm/day | dual Kc |
| `final_wc_top` | Topsoil available water | mm | dual Kc |
| `total_sm_top` | Topsoil total soil moisture | m³/m³ | dual Kc |
| `rtzn_recharge` | Recharge from topsoil to root zone | mm/day | dual Kc |
| `ireq` | Irrigation requirement | mm/day | irrigated |
| `ewreq` | Extra water requirement | mm/day | irrigated |
| `water_blue`, `water_green` | Blue / green water for transpiration | mm/day | irrigated |

---

## Example data

The example data cover the **Po River Basin (Italy) for 1991** and were produced within the **SPHERE project**. They are provided to show the required structure of the input data and to test the installation. For more details on these data please refer to the paper "SPHERE-ERA5: an integrated 1 km resolution reanalysis of climate, snow, hydrology, and irrigation requirements over the Po River basin (Italy)". This will be updated by the DOI of this paper.

- Climate (precipitation and temperature).
- Soil hydraulic properties: derived from HiHydroSoil v2 and SoilGrids.
- Crop parameters and zones (maize): <source>.

Maize is only an example: the model can be run for any crop type except rice, given a crop parameter file in the same format.


**Note on the example temperature files.** To keep them below GitHub's file size limit, the example Tmax, Tmin and Tmean files are stored in packed form: each value is saved as a 16-bit integer with `scale_factor = 0.01` (CF convention), so values are rounded to 0.01 °C (difference from the original data at most ±0.005 °C). AGRHYD reads them through xarray, which applies the scale factor automatically, so no action is needed to run the example.

- If you open these files with software that does not apply `scale_factor` (or with xarray using `mask_and_scale=False`), you will see the stored integers, i.e. temperatures multiplied by 100 (e.g. `2345` instead of `23.45 °C`).
- Packing is only used for the example data. Your own input files do not need to be packed; regular float NetCDF files work as they are.
- If you pack your own data in the same way, note that int16 with `scale_factor = 0.01` only holds values between −327.67 and +327.67, which is fine for temperature in °C but not for variables with larger values.

---

## Citation

If you use AGRHYD, please cite both the model paper and the software:

> Shahmohammadi, A., & Tamea, S. (2026). A two-soil-layer agro-hydrological model for irrigation requirements: Evaluation and trends in the Po River basin. Agricultural Water Management, 338, 110887. https://doi.org/10.1016/j.agwat.2026.110887

> Shahmohammadi, A., & Tamea, S. (2026). AGRHYD: a spatially distributed agro-hydrological model (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25539979

---

## License

MIT License, see [LICENSE](LICENSE).

## Contact

Amirarsalan Shahmohammadi, Politecnico di Torino – amirarsalan.shahmohammadi@polito.it, iashahmohammadi@gmail.com
