"""
Crop data processing module for AGRHYD model
Handles crop phenology, Kc values, and rooting depth calculations
"""
import os
import glob
import rasterio 
import numpy as np 
import matplotlib.pyplot as plt 
from matplotlib.colors import BoundaryNorm, ListedColormap 
from shapely.geometry import Point 
import pandas as pd 
import geopandas as gpd 
import xarray as xr 
from scipy.spatial import cKDTree 
import json
import logging
from datetime import datetime, timedelta
from dask.diagnostics import ProgressBar 
import itertools
import gc
import agrhyd_functions as fun
from datetime import date, datetime


# Configure logging if not already configured
if not logging.getLogger().hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

# Crops of interest dictionary to match with FAO and csv files from water footprint for Nations
crp_names = {
    15: 'wheat',
    56: 'maize',
    27: 'rice',
    44: 'barley',
    71: 'rye',
    79: 'millet',
    83: 'sorghum',
    236: 'soybeans',
    267: 'sunflower seed',
    116: 'potatoes',
    125: 'cassava',
    156: 'sugar Cane',
    157: 'sugar Beets',
    254: 'oil Palm Fruit',
    270: 'rapeseed',
    242: 'groundnuts in shell',
    211: 'pulses nes',
    512: 'citrus fruit nes',
    577: 'dates',
    560: 'grapes',
    328: 'seed cotton',
    661: 'cocoa beans',
    656: 'coffee, green'
}

def get_crop_name(crop_code):
    """Get crop name by crop code."""
    return crp_names.get(crop_code, None)

def get_pixel_centroids(raster_path):
    """Find the centroids in the raster."""
    with rasterio.open(raster_path) as src:
        band1 = src.read(1)
        nodata = src.nodata
        transform = src.transform
        centroids = []
        
        for j in range(src.height):
            for i in range(src.width):
                value = band1[j, i]
                if not np.isnan(value) and value != nodata:
                    x, y = transform * (i + 0.5, j + 0.5)
                    centroids.append((Point(x, y), value))
        
        gdf = gpd.GeoDataFrame(centroids, columns=['geometry', 'value'])
        gdf.set_crs(src.crs, inplace=True)
        return gdf

def find_coord(dataarray, possible_names):
    """Find the coordinate in dataarray."""
    for name in possible_names:
        if name in dataarray.coords:
            return dataarray[name].values
    raise ValueError(f"None of the coordinate names {possible_names} found in the dataarray.")

def any_nan(*args):
    """Check if any required values are NaN."""
    return any(np.isnan(arg) for arg in args)

def get_first_file(directory):
    """List all files and directories in the given directory"""
    files = os.listdir(directory)
    files = [f for f in files if os.path.isfile(os.path.join(directory, f))]
    files.sort()
    return files[0] if files else None


def adjust_for_leap_years(year, ss, se, years_range, s_greenup_s=None, s_greenup_e=None, days_in_years=None, year_idx=None):
    is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)

    ss = np.asarray(ss)
    se = np.asarray(se)
    if s_greenup_e is not None:
        s_greenup_s = np.asarray(s_greenup_s)
        s_greenup_e = np.asarray(s_greenup_e)

    if np.isscalar(ss) and np.isscalar(se):
        if is_leap:
            if ss > 59:
                ss += 1
            if se > 59 and se <= 366:
                se += 1
            if s_greenup_s is not None and s_greenup_s > 59 and s_greenup_s <= 366:
                s_greenup_s += 1
            if s_greenup_e is not None and s_greenup_e > 59 and s_greenup_e <= 366:
                s_greenup_e += 1

        if se > days_in_years[year_idx]:
            days_into_next_year = se - days_in_years[year_idx]
            if year_idx + 1 < len(days_in_years):
                if is_leap_year(years_range[year_idx + 1]):
                    if days_into_next_year > 59:
                        se += 1
            else:
                se = days_in_years[year_idx]

    else:
        if is_leap:
            ss = np.where(ss > 59, ss + 1, ss)
            se = np.where((se > 59) & (se <= 366), se + 1, se)
            if s_greenup_e is not None:
                s_greenup_s = np.where((s_greenup_s > 59) & (s_greenup_s <= 366), s_greenup_s + 1, s_greenup_s)
                s_greenup_e = np.where((s_greenup_e > 59) & (s_greenup_e <= 366), s_greenup_e + 1, s_greenup_e)

        overflow = se > days_in_years[year_idx]
        days_into_next_year = se - days_in_years[year_idx]

        if year_idx + 1 < len(days_in_years):
            next_year = years_range[year_idx + 1]
            next_year_is_leap = (next_year % 4 == 0 and next_year % 100 != 0) or (next_year % 400 == 0)
            if next_year_is_leap:
                se = np.where((overflow) & (days_into_next_year > 59), se + 1, se)
        else:
            se = np.where(overflow, days_in_years[year_idx], se)

    if s_greenup_e is not None:
        return ss, se, s_greenup_s, s_greenup_e
    return ss, se

def is_leap_year(year):
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)

def safe_assign(target, row_idx, start, end, values):
    max_cols = target.shape[1]
    length = end - start
    available = max_cols - start
    if length > available:
        length = available
    if length <= 0:
        return False
    target[row_idx, start:start+length] = values[:length]
    return length == end - start  # False if truncation occurred

def process_crop_data(raster_path, netcdf_file, kc_csv_path, mode, kc_calc, years_range, return_2_dorm):
    """
    Main function to process crop data given the crop code, raster file,
    NetCDF file, and KC CSV file paths.
    Handles mixed crop types (S, P, PE) correctly per pixel.
    """

    Zrmin        = 0.15
    days_in_years = [366 if is_leap_year(y) else 365 for y in years_range]

    # =========================================================================
    # Step 1 — Load NetCDF coordinates
    # =========================================================================
    netcdf_data      = xr.open_dataset(netcdf_file)
    possible_lat_names = ['lat', 'latitude', 'latitudes']
    possible_lon_names = ['lon', 'longitude', 'longitudes']

    lat = find_coord(netcdf_data, possible_lat_names)
    lon = find_coord(netcdf_data, possible_lon_names)
    netcdf_lon = lon
    netcdf_lat = lat

    if netcdf_lon.shape != netcdf_lat.shape:
        lon, lat = np.meshgrid(netcdf_lon, netcdf_lat)
    else:
        lon, lat = netcdf_lon, netcdf_lat

    # =========================================================================
    # Step 2 — Sample raster at NetCDF points
    # =========================================================================
    raster       = rasterio.open(raster_path)
    netcdf_points = np.vstack([lon.ravel(), lat.ravel()]).T
    netcdf_order  = [Point(netcdf_points[x, 0], netcdf_points[x, 1])
                     for x in range(netcdf_points.shape[0])]
    netcdf_order  = gpd.GeoDataFrame(netcdf_order,
                                     columns=['geometry'], crs='EPSG:4326')
    netcdf_order.to_crs(raster.crs, inplace=True)

    coords        = [(point.x, point.y) for point in netcdf_order.geometry]
    raster_values = []
    for val in raster.sample(coords):
        if val[0] == raster.nodata or np.isnan(val[0]):
            raster_values.append(np.nan)
        else:
            raster_values.append(val[0])
    raster.close()

    netcdf_order['raster_value'] = raster_values
    df_final = gpd.GeoDataFrame(
        netcdf_order.reset_index(drop=True),
        geometry='geometry', crs=raster.crs
    )
    df_final.to_crs(epsg=4326, inplace=True)
    df_final['geometry'] = df_final['geometry'].apply(
        lambda geom: Point(round(geom.x, 5), round(geom.y, 5))
    )

    # =========================================================================
    # Step 3 — Merge with Kc CSV
    # =========================================================================
    kc_df        = pd.read_csv(kc_csv_path, delimiter=',')
    df_final_01  = df_final.merge(kc_df, left_on='raster_value',
                                  right_on='idx_kc_value', how='left')
    df_final_01['longitude'] = df_final_01.geometry.x
    df_final_01['latitude']  = df_final_01.geometry.y

    unique_lats  = np.sort(df_final_01['latitude'].unique())
    unique_lons  = np.sort(df_final_01['longitude'].unique())
    df_pivot     = df_final_01.pivot_table(
        index='latitude', columns='longitude', values='DF'
    ).reindex(index=unique_lats, columns=unique_lons)
    DF           = df_pivot.values

    df_unique_raster = (df_final_01
                        .dropna(subset=['idx_kc_value'])
                        .drop_duplicates(subset=['raster_value']))

    # =========================================================================
    # Step 4 — Extract arrays from df_unique_raster
    # =========================================================================
    n_crops   = df_unique_raster.shape[0]
    type_arr  = df_unique_raster['type'].values       # per-pixel type

    t1_values = df_unique_raster['t1'].values.astype(float)
    t5_values = df_unique_raster['t5'].values.astype(float)
    nan_mask  = np.isnan(t1_values)

    # --- per-pixel ss, se, s_greenup_s, s_greenup_e, dorm_len_1, dorm_len_2 ---
    ss          = np.zeros(n_crops, dtype=np.int16)
    se          = np.zeros(n_crops, dtype=np.int16)
    s_greenup_s = np.zeros(n_crops, dtype=np.float32)
    s_greenup_e = np.zeros(n_crops, dtype=np.float32)
    dorm_len_1  = np.zeros(n_crops, dtype=np.int16)
    dorm_len_2  = np.zeros(n_crops, dtype=np.int16)

    L1_raw = np.nan_to_num(df_unique_raster['l1'].values, nan=0).astype(np.int16)
    L2_raw = np.nan_to_num(df_unique_raster['l2'].values, nan=0).astype(np.int16)

    has_perennial = False

    for i in range(n_crops):
        t  = type_arr[i]
        t1 = t1_values[i]
        t5 = t5_values[i]

        if t == 'S':
            ss[i] = int(np.nan_to_num(t1 - 1))
            se[i] = int(np.nan_to_num(t5 - 1))
            # s_greenup_s/e not used for annual crops — leave as 0

        elif t in ('P', 'PE'):
            has_perennial = True
            if nan_mask[i]:
                # No greenup data — zero season
                ss[i] = 0
                se[i] = 0
            else:
                # Full year season for perennial
                ss[i] = 0
                se[i] = 365

                s_greenup_s[i] = t1 - 1
                s_greenup_e[i] = t5 - 1
                dorm_len_1[i]  = int(t1 - 1)
                dorm_len_2[i]  = int(t5 - 1)

                # If season starts mid-stage (l1=l2=0),
                # ss/se should match greenup window only
                if L1_raw[i] == 0 and L2_raw[i] == 0:
                    ss[i] = int(s_greenup_s[i])
                    se[i] = int(s_greenup_e[i])

    ini_len = np.nan_to_num(
        df_unique_raster['t2'].values - 1, nan=0).astype(np.int16)
    dev_len = np.nan_to_num(
        df_unique_raster['t3'].values - 1, nan=0).astype(np.int16)
    mid_len = np.nan_to_num(
        df_unique_raster['t4'].values - 1, nan=0).astype(np.int16)

    L1 = L1_raw
    L2 = L2_raw
    L3 = np.nan_to_num(df_unique_raster['l3'].values, nan=0).astype(np.int16)
    L4 = np.nan_to_num(df_unique_raster['l4'].values, nan=0).astype(np.int16)

    # --- Kc / LAI / FC parameters ---
    if kc_calc == 1:
        kc_ini  = df_unique_raster['kc_1'].values
        kc_mid  = df_unique_raster['kc_2'].values
        kc_end  = df_unique_raster['kc_3'].values
        # kc_dorm  = np.where(
        #     np.isin(type_arr, ['P', 'PE']),
        #     df_unique_raster['kcb_dorm'].values if 'kcb_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
        #     0.0
        # )
        lai_ini  = df_unique_raster['LAI_1'].values
        lai_mid  = df_unique_raster['LAI_2'].values
        lai_end  = df_unique_raster['LAI_3'].values
        # lai_dorm = np.where(
        #     np.isin(type_arr, ['P', 'PE']),
        #     df_unique_raster['LAI_dorm'].values if 'LAI_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
        #     0.0
        # )
        fc_ini  = df_unique_raster['FC_1'].values
        fc_mid  = df_unique_raster['FC_2'].values
        fc_end  = df_unique_raster['FC_3'].values
        # fc_dorm  = np.where(
        #     np.isin(type_arr, ['P', 'PE']),
        #     df_unique_raster['FC_dorm'].values if 'FC_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
        #     0.0
        # )
    else:
        kc_dorm  = np.where(
            np.isin(type_arr, ['P', 'PE']),
            df_unique_raster['kcb_dorm'].values if 'kcb_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
            0.0
        )
        lai_dorm = np.where(
            np.isin(type_arr, ['P', 'PE']),
            df_unique_raster['LAI_dorm'].values if 'LAI_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
            0.0
        )
        fc_dorm  = np.where(
            np.isin(type_arr, ['P', 'PE']),
            df_unique_raster['FC_dorm'].values if 'FC_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
            0.0
        )

        kc_ini   = df_unique_raster['kcb_1'].values
        kc_mid   = df_unique_raster['kcb_2'].values
        kc_end   = df_unique_raster['kcb_3'].values
        kc_max = df_unique_raster['kc_2'].values 
        # kcmax_ini = df_unique_raster['kc_1'].values
        # kcmax_mid = df_unique_raster['kc_2'].values
        # kcmax_end = df_unique_raster['kc_3'].values
        lai_ini  = df_unique_raster['LAI_1'].values
        lai_mid  = df_unique_raster['LAI_2'].values
        lai_end  = df_unique_raster['LAI_3'].values
        fc_ini   = df_unique_raster['FC_1'].values
        fc_mid   = df_unique_raster['FC_2'].values
        fc_end   = df_unique_raster['FC_3'].values

    RD1      = df_unique_raster['RD1'].values
    RD2      = df_unique_raster['RD2'].values

    # =========================================================================
    # Step 5 — Repeat arrays across years + compute adjusted indices
    # =========================================================================
    rows = len(years_range)
    cols = n_crops

    adjusted_ss_tot          = [[None]*cols for _ in range(rows)]
    adjusted_se_tot          = [[None]*cols for _ in range(rows)]
    adjusted_s_greenup_s_tot = [[None]*cols for _ in range(rows)]
    adjusted_s_greenup_e_tot = [[None]*cols for _ in range(rows)]
    dorm_len_1_ad            = [[None]*cols for _ in range(rows)]
    dorm_len_2_ad            = [[None]*cols for _ in range(rows)]
    ini_len_ad               = [[None]*cols for _ in range(rows)]
    dev_len_ad               = [[None]*cols for _ in range(rows)]
    mid_len_ad               = [[None]*cols for _ in range(rows)]

    column_counter = 0
    for year_idx, year in enumerate(years_range):
        num_days = days_in_years[year_idx]

        result = adjust_for_leap_years(
            year, ss, se, years_range,
            s_greenup_s, s_greenup_e, days_in_years, year_idx
        )
        if len(result) == 4:
            adjusted_ss, adjusted_se, adj_gup_s, adj_gup_e = result
            adjusted_s_greenup_s_tot[year_idx] = column_counter + adj_gup_s
            adjusted_s_greenup_e_tot[year_idx] = column_counter + adj_gup_e
        else:
            adjusted_ss, adjusted_se = result
            adjusted_s_greenup_s_tot[year_idx] = \
                column_counter + s_greenup_s.astype(np.int16)
            adjusted_s_greenup_e_tot[year_idx] = \
                column_counter + s_greenup_e.astype(np.int16)

        adjusted_ss_tot[year_idx] = column_counter + adjusted_ss
        adjusted_se_tot[year_idx] = column_counter + adjusted_se
        dorm_len_1_ad[year_idx]   = column_counter + dorm_len_1
        dorm_len_2_ad[year_idx]   = column_counter + dorm_len_2
        ini_len_ad[year_idx]      = column_counter + ini_len
        dev_len_ad[year_idx]      = column_counter + dev_len
        mid_len_ad[year_idx]      = column_counter + mid_len

        column_counter += num_days

    # Flatten adjusted index arrays
    adjusted_ss_tot          = np.concatenate(adjusted_ss_tot).ravel().astype(np.int16)
    adjusted_se_tot          = np.concatenate(adjusted_se_tot).ravel().astype(np.int16)
    adjusted_s_greenup_s_tot = np.concatenate(adjusted_s_greenup_s_tot).ravel().astype(np.int16)
    adjusted_s_greenup_e_tot = np.concatenate(adjusted_s_greenup_e_tot).ravel().astype(np.int16)
    dorm_len_1_ad            = np.concatenate(dorm_len_1_ad).ravel().astype(np.int16)
    dorm_len_2_ad            = np.concatenate(dorm_len_2_ad).ravel().astype(np.int16)
    ini_len_ad               = np.concatenate(ini_len_ad).ravel().astype(np.int16)
    dev_len_ad               = np.concatenate(dev_len_ad).ravel().astype(np.int16)
    mid_len_ad               = np.concatenate(mid_len_ad).ravel().astype(np.int16)

    # Repeat parameter arrays across years
    def rep(arr):
        return np.concatenate(
            list(itertools.repeat(arr, len(years_range)))
        ).ravel()

    type_rep     = rep(type_arr)
    kc_ini       = rep(kc_ini).astype(np.float16)
    kc_mid       = rep(kc_mid).astype(np.float16)
    kc_end       = rep(kc_end).astype(np.float16)
    # kc_dorm      = rep(kc_dorm).astype(np.float16)
    lai_ini      = rep(lai_ini).astype(np.float16)
    lai_mid      = rep(lai_mid).astype(np.float16)
    lai_end      = rep(lai_end).astype(np.float16)
    # lai_dorm     = rep(lai_dorm).astype(np.float16)
    fc_ini       = rep(fc_ini).astype(np.float16)
    fc_mid       = rep(fc_mid).astype(np.float16)
    fc_end       = rep(fc_end).astype(np.float16)
    # fc_dorm      = rep(fc_dorm).astype(np.float16)
    RD1          = rep(RD1).astype(np.float16)
    RD2          = rep(RD2).astype(np.float16)
    L1           = rep(L1).astype(np.int16)
    L2           = rep(L2).astype(np.int16)
    L3           = rep(L3).astype(np.int16)
    L4           = rep(L4).astype(np.int16)
    if kc_calc == 2:
        # kcmax_ini = rep(kcmax_ini).astype(np.float16)
        # kcmax_mid = rep(kcmax_mid).astype(np.float16)
        # kcmax_end = rep(kcmax_end).astype(np.float16)
        kc_max = rep(kc_max).astype(np.float16)
        kc_dorm      = rep(kc_dorm).astype(np.float16)
        lai_dorm     = rep(lai_dorm).astype(np.float16)
        fc_dorm      = rep(fc_dorm).astype(np.float16)

    size = len(years_range) * n_crops

    # =========================================================================
    # Step 6 — Preallocate output arrays
    # =========================================================================
    n_cols         = int(np.max(adjusted_se_tot))
    kc_year_output  = np.zeros((size, n_cols), dtype=np.float16)
    kcmax_year_output = np.zeros((size, n_cols), dtype=np.float16)
    drd_year_output = np.zeros((size, n_cols), dtype=np.float16)
    lai_year_output = np.zeros((size, n_cols), dtype=np.float16)
    fc_year_output  = np.zeros((size, n_cols), dtype=np.float16)

    # =========================================================================
    # Step 7 — first_active_stage per pixel
    # =========================================================================
    stage_lens         = np.stack([L1, L2, L3, L4], axis=1)
    first_active_stage = np.array([
        next((i for i, l in enumerate(row) if l > 0), 3)
        for row in stage_lens
    ])

    # =========================================================================
    # Kc_max will be the the same across the season as the upper bound of atmospheric demand
    # =========================================================================
    if kc_calc == 2:
        for idx in range(size):
            start = adjusted_ss_tot[idx]
            end = adjusted_se_tot[idx]
            kcmax_year_output[idx, start:end] = kc_max[idx]
    # =========================================================================
    # Stage 0 — Dormancy
    # Skipped per pixel if: not perennial OR first active stage >= 2
    # =========================================================================
    for idx in range(size):
        if kc_calc == 1:         
            continue
        if type_rep[idx] not in ('P', 'PE'):
            continue
        if first_active_stage[idx] >= 2:
            continue

        start = adjusted_ss_tot[idx]
        end   = dorm_len_1_ad[idx]
        if start >= end:
            continue

        kc_year_output[idx,  start:end] = kc_dorm[idx]
        lai_year_output[idx, start:end] = lai_dorm[idx]
        fc_year_output[idx,  start:end] = fc_dorm[idx]
        # if kc_calc == 2:
        #     kcmax_year_output[idx, start:end] = kcmax_ini[idx]

    # =========================================================================
    # Stage 1 — Dormancy transition to budbreak
    # Skipped per pixel if: not perennial OR first active stage >= 2
    # =========================================================================
    for idx in range(size):
        if kc_calc == 1:          
            continue
        if type_rep[idx] not in ('P', 'PE'):
            continue
        if first_active_stage[idx] >= 2:
            continue

        start  = dorm_len_1_ad[idx]
        end    = adjusted_s_greenup_s_tot[idx]
        length = end - start
        if length <= 0:
            continue

        kc_vals  = np.linspace(kc_dorm[idx],  kc_ini[idx],  length)
        lai_vals = np.linspace(lai_dorm[idx], lai_ini[idx], length)
        fc_vals  = np.linspace(fc_dorm[idx],  fc_ini[idx],  length)

        if not safe_assign(kc_year_output,  idx, start, end, kc_vals):
            print(f"[Kc  Truncated S1] idx={idx}"); continue
        if not safe_assign(lai_year_output, idx, start, end, lai_vals):
            print(f"[LAI Truncated S1] idx={idx}"); continue
        if not safe_assign(fc_year_output,  idx, start, end, fc_vals):
            print(f"[FC  Truncated S1] idx={idx}"); continue
        # if kc_calc == 2:
        #     kcmax_year_output[idx, start:end] = kcmax_ini[idx]

    # =========================================================================
    # Stage 2 — Initial phase
    # Skipped if first_active_stage > 0 (L1 = 0)
    # =========================================================================
    for idx in range(size):
        if first_active_stage[idx] > 0:
            continue

        start = (adjusted_s_greenup_s_tot[idx]
                 if type_rep[idx] in ('P', 'PE')
                 else adjusted_ss_tot[idx])
        end   = ini_len_ad[idx]
        if start >= end:
            continue

        kc_year_output[idx,  start:end] = kc_ini[idx]
        lai_year_output[idx, start:end] = lai_ini[idx]
        fc_year_output[idx,  start:end] = fc_ini[idx]
        # if kc_calc == 2:
        #     kcmax_year_output[idx, start:end] = kcmax_ini[idx]

    # =========================================================================
    # Stage 3 — Development phase
    # Skipped if first_active_stage > 1 (L1=L2=0)
    # =========================================================================
    for idx in range(size):
        if first_active_stage[idx] > 1:
            continue

        start  = ini_len_ad[idx]
        end    = dev_len_ad[idx]
        length = end - start
        if length <= 0:
            continue

        kc_vals  = np.linspace(kc_ini[idx],  kc_mid[idx],  length)
        lai_vals = np.linspace(lai_ini[idx], lai_mid[idx], length)
        fc_vals  = np.linspace(fc_ini[idx],  fc_mid[idx],  length)

        if not safe_assign(kc_year_output,  idx, start, end, kc_vals):
            print(f"[Kc  Truncated S3] idx={idx}"); continue
        if not safe_assign(lai_year_output, idx, start, end, lai_vals):
            print(f"[LAI Truncated S3] idx={idx}"); continue
        if not safe_assign(fc_year_output,  idx, start, end, fc_vals):
            print(f"[FC  Truncated S3] idx={idx}"); continue
        # if kc_calc == 2:
        #     kcmax_vals = np.linspace(kcmax_ini[idx], kcmax_mid[idx], length)
        #     if not safe_assign(kcmax_year_output, idx, start, end, kcmax_vals):
        #         print(f"[Kcmax Truncated S3] idx={idx}"); continue

    # =========================================================================
    # Stage 4 — Mid phase
    # Uses kc_mid directly if first_active_stage >= 2 (nothing written before)
    # =========================================================================
    for idx in range(size):
        start = dev_len_ad[idx]
        end   = mid_len_ad[idx]
        if start >= end:
            continue
        if start - 1 >= kc_year_output.shape[1]:
            continue

        if first_active_stage[idx] >= 2:
            kc_mid_val   = kc_mid[idx]
            lai_mid_val  = lai_mid[idx]
            fc_mid_val   = fc_mid[idx]
            # kcmax_mid_val = kcmax_mid[idx] if kc_calc == 2 else 0.0
        else:
            kc_mid_val   = kc_year_output[idx,  start - 1]
            lai_mid_val  = lai_year_output[idx, start - 1]
            fc_mid_val   = fc_year_output[idx,  start - 1]
            # kcmax_mid_val = (kcmax_year_output[idx, start - 1]
            #                  if kc_calc == 2 else 0.0)

        kc_year_output[idx,  start:end] = kc_mid_val
        lai_year_output[idx, start:end] = lai_mid_val
        fc_year_output[idx,  start:end] = fc_mid_val
        # if kc_calc == 2:
        #     kcmax_year_output[idx, start:end] = kcmax_mid_val

    # =========================================================================
    # Stage 5 — Late phase
    # Per-pixel end: S → adjusted_se_tot, P/PE → adjusted_s_greenup_e_tot
    # Falls back to kc_mid if previous position is zero/unwritten
    # =========================================================================
    for idx in range(size):
        start = mid_len_ad[idx]
        end   = (adjusted_se_tot[idx]
                 if type_rep[idx] == 'S'
                 else adjusted_s_greenup_e_tot[idx])

        if start >= end:
            continue
        if start - 1 >= kc_year_output.shape[1]:
            continue

        length  = end - start
        prev_kc = kc_year_output[idx, start - 1]

        if prev_kc == 0 or np.isnan(prev_kc):
            kc_start_val  = kc_mid[idx]
            lai_start_val = lai_mid[idx]
            fc_start_val  = fc_mid[idx]
            # kcmax_start_val = kcmax_mid[idx] if kc_calc == 2 else 0.0
        else:
            kc_start_val  = prev_kc
            lai_start_val = lai_year_output[idx, start - 1]
            fc_start_val  = fc_year_output[idx,  start - 1]
            # kcmax_start_val = (kcmax_year_output[idx, start - 1]
            #                    if kc_calc == 2 else 0.0)

        kc_vals  = np.linspace(kc_start_val,  kc_end[idx],  length)
        lai_vals = np.linspace(lai_start_val, lai_end[idx], length)
        fc_vals  = np.linspace(fc_start_val,  fc_end[idx],  length)

        if not safe_assign(kc_year_output,  idx, start, end, kc_vals):
            print(f"[Kc  Truncated S5] idx={idx}"); continue
        if not safe_assign(lai_year_output, idx, start, end, lai_vals):
            print(f"[LAI Truncated S5] idx={idx}"); continue
        if not safe_assign(fc_year_output,  idx, start, end, fc_vals):
            print(f"[FC  Truncated S5] idx={idx}"); continue
        # if kc_calc == 2:
        #     kcmax_vals = np.linspace(kcmax_start_val, kcmax_end[idx], length)
        #     if not safe_assign(kcmax_year_output, idx, start, end, kcmax_vals):
        #         print(f"[Kcmax Truncated S5] idx={idx}"); continue

    # =========================================================================
    # Stage 6 — Return to dormancy
    # Skipped per pixel if: not perennial OR first_active_stage >= 2 or not return to dormancy is considered which is mainly for irrigated mode
    # Per-pixel P vs PE distinction
    # =========================================================================
    for idx in range(size):
        if kc_calc == 1:          
            continue
        if return_2_dorm:
            if type_rep[idx] not in ('P', 'PE'):
                continue
            if first_active_stage[idx] >= 2:
                continue

            start = adjusted_s_greenup_e_tot[idx]
            end   = adjusted_se_tot[idx]
            if start >= end:
                continue
            if start - 1 >= kc_year_output.shape[1]:
                continue

            if type_rep[idx] == 'P':
                kc_year_output[idx,  start:end] = kc_dorm[idx]
                lai_year_output[idx, start:end] = lai_dorm[idx]
                fc_year_output[idx,  start:end] = fc_dorm[idx]
                # if kc_calc == 2:
                #     kcmax_year_output[idx, start:end] = kcmax_ini[idx]

            else:  # PE
                length   = end - start
                kc_vals  = np.linspace(
                    kc_year_output[idx,  start-1], kc_dorm[idx],  length+1)[1:]
                lai_vals = np.linspace(
                    lai_year_output[idx, start-1], lai_dorm[idx], length+1)[1:]
                fc_vals  = np.linspace(
                    fc_year_output[idx,  start-1], fc_dorm[idx],  length+1)[1:]

                if not safe_assign(kc_year_output,  idx, start, end, kc_vals):
                    print(f"[Kc  Truncated S6] idx={idx}"); continue
                if not safe_assign(lai_year_output, idx, start, end, lai_vals):
                    print(f"[LAI Truncated S6] idx={idx}"); continue
                if not safe_assign(fc_year_output,  idx, start, end, fc_vals):
                    print(f"[FC  Truncated S6] idx={idx}"); continue
                # if kc_calc == 2:
                #     kcmax_vals = np.linspace(
                #         kcmax_year_output[idx, start-1], kcmax_ini[idx],
                #         length+1)[1:]
                #     if not safe_assign(kcmax_year_output, idx, start, end,
                #                        kcmax_vals):
                #         print(f"[Kcmax Truncated S6] idx={idx}"); continue
        else:
            continue

    # =========================================================================
    # drd — Daily Rooting Depth
    # =========================================================================

    # Stage 1: Initial value at season/greenup start
    for idx in range(size):
        col_idx = (adjusted_s_greenup_s_tot[idx]
                   if type_rep[idx] in ('P', 'PE')
                   else adjusted_ss_tot[idx])
        if col_idx >= drd_year_output.shape[1]:
            continue
        drd_year_output[idx, col_idx] = (Zrmin
                                          if type_rep[idx] == 'S'
                                          else RD2[idx])

    # Stage 2: Development phase — rooting depth increases
    for idx in range(size):
        if first_active_stage[idx] > 1:
            continue

        start = (adjusted_s_greenup_s_tot[idx]
                 if type_rep[idx] in ('P', 'PE')
                 else adjusted_ss_tot[idx])
        end              = dev_len_ad[idx]
        dev_phase_length = end - start
        if dev_phase_length <= 0:
            continue

        t = np.arange(1, dev_phase_length + 1) / dev_phase_length
        if type_rep[idx] == 'S':
            vals = (Zrmin + (RD1[idx] - Zrmin) * t if mode == 2
                    else Zrmin + (RD2[idx] - Zrmin) * t)
        else:
            vals = np.full(dev_phase_length, RD2[idx])

        safe_assign(drd_year_output, idx, start, end, vals)

    # Stage 3: Constant rooting depth through mid and late season
    for idx in range(size):
        # For mid-start crops, start from greenup start
        if first_active_stage[idx] >= 2:
            start = (adjusted_s_greenup_s_tot[idx]
                     if type_rep[idx] in ('P', 'PE')
                     else adjusted_ss_tot[idx])
        else:
            start = dev_len_ad[idx]

        end = (adjusted_s_greenup_e_tot[idx]
               if type_rep[idx] in ('P', 'PE')
               else adjusted_se_tot[idx])

        if start >= end:
            continue

        val = (RD1[idx] if (type_rep[idx] == 'S' and mode == 2)
               else RD2[idx])
        drd_year_output[idx, start:end] = val

    # Stage 4: Dormancy period — keep RD2 (roots persist through winter)
    for idx in range(size):
        if type_rep[idx] not in ('P', 'PE'):
            continue
        if first_active_stage[idx] >= 2:
            continue

        # Pre-season dormancy
        s1 = adjusted_ss_tot[idx]
        e1 = adjusted_s_greenup_s_tot[idx]
        if s1 < e1:
            drd_year_output[idx, s1:e1] = RD2[idx]

        # Post-season dormancy
        s2 = adjusted_s_greenup_e_tot[idx]
        e2 = adjusted_se_tot[idx]
        if s2 < e2:
            drd_year_output[idx, s2:e2] = RD2[idx]

    # =========================================================================
    # Step 8 — Build output DataFrames and 3D arrays
    # =========================================================================
    raster_len = df_unique_raster['raster_value'].shape[0]
    kc_len     = kc_year_output.shape[0]
    chunk_size = raster_len
    num_chunks = kc_len // chunk_size

    def make_df(arr):
        return pd.DataFrame(arr[:chunk_size],
                            index=df_unique_raster['raster_value'],
                            columns=range(arr.shape[1]))

    kc_output    = make_df(kc_year_output)
    kcmax_output = make_df(kcmax_year_output)
    lai_output   = make_df(lai_year_output)
    fc_output    = make_df(fc_year_output)
    drd_output   = make_df(drd_year_output)

    for chunk_idx in range(1, num_chunks):
        s = chunk_idx * chunk_size
        e = s + chunk_size
        kc_output    = kc_output.mask(kc_output == 0,
                                       kc_year_output[s:e])
        kcmax_output = kcmax_output.mask(kcmax_output == 0,
                                          kcmax_year_output[s:e])
        lai_output   = lai_output.mask(lai_output == 0,
                                        lai_year_output[s:e])
        fc_output    = fc_output.mask(fc_output == 0,
                                       fc_year_output[s:e])
        drd_output   = drd_output.mask(drd_output == 0,
                                        drd_year_output[s:e])

    num_days  = kc_output.shape[1]
    df_coords = df_final[['raster_value', 'geometry']].copy()
    df_coords['lat'] = df_coords['geometry'].apply(lambda p: p.y)
    df_coords['lon'] = df_coords['geometry'].apply(lambda p: p.x)
    df_coords = df_coords.drop(columns=['geometry'])

    for df in [kc_output, kcmax_output, lai_output,
               fc_output, drd_output, df_coords]:
        df = df.apply(pd.to_numeric, downcast='float')

    import dask.dataframe as dd

    def to_dd(df):
        return dd.from_pandas(df, npartitions=10)

    kc_dd    = to_dd(kc_output)
    kcmax_dd = to_dd(kcmax_output)
    lai_dd   = to_dd(lai_output)
    fc_dd    = to_dd(fc_output)
    drd_dd   = to_dd(drd_output)
    coord_dd = to_dd(df_coords)
    coord_dd['original_order'] = coord_dd.index

    def merge_dd(data_dd):
        return (data_dd
                .merge(coord_dd, left_index=True,
                       right_on='raster_value', how='right')
                .set_index('original_order')
                .compute()
                .sort_index())

    kc_m    = merge_dd(kc_dd)
    kcmax_m = merge_dd(kcmax_dd)
    lai_m   = merge_dd(lai_dd)
    fc_m    = merge_dd(fc_dd)
    drd_m   = merge_dd(drd_dd)

    unique_lat  = sorted(kc_m['lat'].unique())
    unique_lon  = sorted(kc_m['lon'].unique())
    lat_to_idx  = {la: i for i, la in enumerate(unique_lat)}
    lon_to_idx  = {lo: i for i, lo in enumerate(unique_lon)}
    lat_size    = len(unique_lat)
    lon_size    = len(unique_lon)

    kc_3d    = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)
    kcmax_3d = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)
    lai_3d   = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)
    fc_3d    = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)
    drd_3d   = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)

    lat_idx = kc_m['lat'].map(lat_to_idx).values.astype(int)
    lon_idx = kc_m['lon'].map(lon_to_idx).values.astype(int)
    day_cols = list(range(num_days))

    kc_v    = kc_m[day_cols].values
    kcmax_v = kcmax_m[day_cols].values
    lai_v   = lai_m[day_cols].values
    fc_v    = fc_m[day_cols].values
    drd_v   = drd_m[day_cols].values

    for day in range(num_days):
        kc_3d[day,    lat_idx, lon_idx] = kc_v[:,    day].astype(np.float16)
        kcmax_3d[day, lat_idx, lon_idx] = kcmax_v[:, day].astype(np.float16)
        lai_3d[day,   lat_idx, lon_idx] = lai_v[:,   day].astype(np.float16)
        fc_3d[day,    lat_idx, lon_idx] = fc_v[:,    day].astype(np.float16)
        drd_3d[day,   lat_idx, lon_idx] = drd_v[:,   day].astype(np.float16)

    coords_xr = {'day': np.arange(num_days),
                 'lat': unique_lat, 'lon': unique_lon}
    dims_3d   = ['day', 'lat', 'lon']

    kc_xr    = xr.DataArray(kc_3d,    dims=dims_3d, coords=coords_xr)
    kcmax_xr = xr.DataArray(kcmax_3d, dims=dims_3d, coords=coords_xr)
    lai_xr   = xr.DataArray(lai_3d,   dims=dims_3d, coords=coords_xr)
    fc_xr    = xr.DataArray(fc_3d,    dims=dims_3d, coords=coords_xr)
    drd_xr   = xr.DataArray(drd_3d,   dims=dims_3d, coords=coords_xr)
    DF_xr    = xr.DataArray(DF, dims=['lat', 'lon'],
                             coords={'lat': unique_lat, 'lon': unique_lon})

    final_dataset = xr.Dataset({
        'kc': kc_xr, 'kcmax': kcmax_xr,
        'lai': lai_xr, 'fc': fc_xr,
        'drd': drd_xr, 'DF': DF_xr
    })

    return final_dataset



def process_crop_data_masked(raster_path, netcdf_file, kc_csv_path, mode, kc_calc, years_range, mask_start_date, mask_end_date, return_2_dorm):
    """
    Main function to process crop data given the crop code, raster file,
    NetCDF file, and KC CSV file paths.
    Handles mixed crop types (S, P, PE) correctly per pixel.
    Applies date masking to extract only the growing season period.

    Parameters:
    -----------
    raster_path : str
        Path to raster file with province codes
    netcdf_file : str
        Path to NetCDF file
    kc_csv_path : str
        Path to KC CSV file
    mode : int
        Processing mode
    kc_calc : int
        Crop coefficient calculation method (1=single, 2=dual)
    years_range : range
        Range of years to process
    mask_start_date : tuple or str
        Start date to preserve data. Format: (month, day) or 'MM-DD'
    mask_end_date : tuple or str
        End date to preserve data. Format: (month, day) or 'MM-DD'

    Returns:
    --------
    masked_dataset : xarray.Dataset
    valid_day_indices : np.ndarray
    """

    # Parse dates
    def parse_date(date_input):
        if isinstance(date_input, str):
            month, day = map(int, date_input.split('-'))
            return (month, day)
        return date_input

    mask_start_date = parse_date(mask_start_date)
    mask_end_date   = parse_date(mask_end_date)

    Zrmin         = 0.15
    days_in_years = [366 if is_leap_year(y) else 365 for y in years_range]

    # =========================================================================
    # Step 1 — Load NetCDF coordinates
    # =========================================================================
    netcdf_data        = xr.open_dataset(netcdf_file)
    possible_lat_names = ['lat', 'latitude', 'latitudes']
    possible_lon_names = ['lon', 'longitude', 'longitudes']

    lat = find_coord(netcdf_data, possible_lat_names)
    lon = find_coord(netcdf_data, possible_lon_names)
    netcdf_lon = lon
    netcdf_lat = lat

    if netcdf_lon.shape != netcdf_lat.shape:
        lon, lat = np.meshgrid(netcdf_lon, netcdf_lat)
    else:
        lon, lat = netcdf_lon, netcdf_lat

    # =========================================================================
    # Step 2 — Sample raster at NetCDF points
    # =========================================================================
    raster        = rasterio.open(raster_path)
    netcdf_points = np.vstack([lon.ravel(), lat.ravel()]).T
    netcdf_order  = [Point(netcdf_points[x, 0], netcdf_points[x, 1])
                     for x in range(netcdf_points.shape[0])]
    netcdf_order  = gpd.GeoDataFrame(netcdf_order,
                                     columns=['geometry'], crs='EPSG:4326')
    netcdf_order.to_crs(raster.crs, inplace=True)

    coords        = [(point.x, point.y) for point in netcdf_order.geometry]
    raster_values = []
    for val in raster.sample(coords):
        if val[0] == raster.nodata or np.isnan(val[0]):
            raster_values.append(np.nan)
        else:
            raster_values.append(val[0])
    raster.close()

    netcdf_order['raster_value'] = raster_values
    df_final = gpd.GeoDataFrame(
        netcdf_order.reset_index(drop=True),
        geometry='geometry', crs=raster.crs
    )
    df_final.to_crs(epsg=4326, inplace=True)
    df_final['geometry'] = df_final['geometry'].apply(
        lambda geom: Point(round(geom.x, 5), round(geom.y, 5))
    )

    # =========================================================================
    # Step 3 — Merge with Kc CSV
    # =========================================================================
    kc_df       = pd.read_csv(kc_csv_path, delimiter=',')
    df_final_01 = df_final.merge(kc_df, left_on='raster_value',
                                 right_on='idx_kc_value', how='left')
    df_final_01['longitude'] = df_final_01.geometry.x
    df_final_01['latitude']  = df_final_01.geometry.y

    unique_lats = np.sort(df_final_01['latitude'].unique())
    unique_lons = np.sort(df_final_01['longitude'].unique())
    df_pivot    = df_final_01.pivot_table(
        index='latitude', columns='longitude', values='DF'
    ).reindex(index=unique_lats, columns=unique_lons)
    DF          = df_pivot.values

    df_unique_raster = (df_final_01
                        .dropna(subset=['idx_kc_value'])
                        .drop_duplicates(subset=['raster_value']))

    # =========================================================================
    # Step 4 — Extract arrays from df_unique_raster (per pixel)
    # =========================================================================
    n_crops   = df_unique_raster.shape[0]
    type_arr  = df_unique_raster['type'].values

    t1_values = df_unique_raster['t1'].values.astype(float)
    t5_values = df_unique_raster['t5'].values.astype(float)
    nan_mask  = np.isnan(t1_values)

    ss          = np.zeros(n_crops, dtype=np.int16)
    se          = np.zeros(n_crops, dtype=np.int16)
    s_greenup_s = np.zeros(n_crops, dtype=np.float32)
    s_greenup_e = np.zeros(n_crops, dtype=np.float32)
    dorm_len_1  = np.zeros(n_crops, dtype=np.int16)
    dorm_len_2  = np.zeros(n_crops, dtype=np.int16)

    L1_raw = np.nan_to_num(df_unique_raster['l1'].values, nan=0).astype(np.int16)
    L2_raw = np.nan_to_num(df_unique_raster['l2'].values, nan=0).astype(np.int16)

    for i in range(n_crops):
        t  = type_arr[i]
        t1 = t1_values[i]
        t5 = t5_values[i]

        if t == 'S':
            ss[i] = int(np.nan_to_num(t1 - 1))
            se[i] = int(np.nan_to_num(t5 - 1))

        elif t in ('P', 'PE'):
            if nan_mask[i]:
                ss[i] = 0
                se[i] = 0
            else:
                ss[i] = 0
                se[i] = 365

                s_greenup_s[i] = t1 - 1
                s_greenup_e[i] = t5 - 1
                dorm_len_1[i]  = int(t1 - 1)
                dorm_len_2[i]  = int(t5 - 1)

                # Mid-start crops: ss/se match greenup window only
                if L1_raw[i] == 0 and L2_raw[i] == 0:
                    ss[i] = int(s_greenup_s[i])
                    se[i] = int(s_greenup_e[i])

    ini_len = np.nan_to_num(
        df_unique_raster['t2'].values - 1, nan=0).astype(np.int16)
    dev_len = np.nan_to_num(
        df_unique_raster['t3'].values - 1, nan=0).astype(np.int16)
    mid_len = np.nan_to_num(
        df_unique_raster['t4'].values - 1, nan=0).astype(np.int16)

    L1 = L1_raw
    L2 = L2_raw
    L3 = np.nan_to_num(df_unique_raster['l3'].values, nan=0).astype(np.int16)
    L4 = np.nan_to_num(df_unique_raster['l4'].values, nan=0).astype(np.int16)

    # --- Kc / LAI / FC parameters ---
    if kc_calc == 1:
        kc_ini  = df_unique_raster['kc_1'].values
        kc_mid  = df_unique_raster['kc_2'].values
        kc_end  = df_unique_raster['kc_3'].values
        # kc_dorm  = np.where(
        #     np.isin(type_arr, ['P', 'PE']),
        #     df_unique_raster['kcb_dorm'].values if 'kcb_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
        #     0.0
        # )
        lai_ini  = df_unique_raster['LAI_1'].values
        lai_mid  = df_unique_raster['LAI_2'].values
        lai_end  = df_unique_raster['LAI_3'].values
        # lai_dorm = np.where(
        #     np.isin(type_arr, ['P', 'PE']),
        #     df_unique_raster['LAI_dorm'].values if 'LAI_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
        #     0.0
        # )
        fc_ini  = df_unique_raster['FC_1'].values
        fc_mid  = df_unique_raster['FC_2'].values
        fc_end  = df_unique_raster['FC_3'].values
        # fc_dorm  = np.where(
        #     np.isin(type_arr, ['P', 'PE']),
        #     df_unique_raster['FC_dorm'].values if 'FC_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
        #     0.0
        # )
    else:
        kc_dorm  = np.where(
            np.isin(type_arr, ['P', 'PE']),
            df_unique_raster['kcb_dorm'].values if 'kcb_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
            0.0
        )
        lai_dorm = np.where(
            np.isin(type_arr, ['P', 'PE']),
            df_unique_raster['LAI_dorm'].values if 'LAI_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
            0.0
        )
        fc_dorm  = np.where(
            np.isin(type_arr, ['P', 'PE']),
            df_unique_raster['FC_dorm'].values if 'FC_dorm' in df_unique_raster.columns else np.zeros(len(df_unique_raster)),
            0.0
        )
        kc_ini    = df_unique_raster['kcb_1'].values
        kc_mid    = df_unique_raster['kcb_2'].values
        kc_end    = df_unique_raster['kcb_3'].values
        kc_max = df_unique_raster['kc_2'].values 
        # kcmax_ini = df_unique_raster['kc_1'].values
        # kcmax_mid = df_unique_raster['kc_2'].values
        # kcmax_end = df_unique_raster['kc_3'].values
        lai_ini   = df_unique_raster['LAI_1'].values
        lai_mid   = df_unique_raster['LAI_2'].values
        lai_end   = df_unique_raster['LAI_3'].values
        fc_ini    = df_unique_raster['FC_1'].values
        fc_mid    = df_unique_raster['FC_2'].values
        fc_end    = df_unique_raster['FC_3'].values

    RD1 = df_unique_raster['RD1'].values
    RD2 = df_unique_raster['RD2'].values
     
    # =========================================================================
    # Step 5 — Repeat arrays across years + compute adjusted indices
    # =========================================================================
    rows = len(years_range)
    cols = n_crops

    adjusted_ss_tot          = [[None]*cols for _ in range(rows)]
    adjusted_se_tot          = [[None]*cols for _ in range(rows)]
    adjusted_s_greenup_s_tot = [[None]*cols for _ in range(rows)]
    adjusted_s_greenup_e_tot = [[None]*cols for _ in range(rows)]
    dorm_len_1_ad            = [[None]*cols for _ in range(rows)]
    dorm_len_2_ad            = [[None]*cols for _ in range(rows)]
    ini_len_ad               = [[None]*cols for _ in range(rows)]
    dev_len_ad               = [[None]*cols for _ in range(rows)]
    mid_len_ad               = [[None]*cols for _ in range(rows)]

    column_counter = 0
    for year_idx, year in enumerate(years_range):
        num_days = days_in_years[year_idx]

        result = adjust_for_leap_years(
            year, ss, se, years_range,
            s_greenup_s, s_greenup_e, days_in_years, year_idx
        )
        if len(result) == 4:
            adjusted_ss, adjusted_se, adj_gup_s, adj_gup_e = result
            adjusted_s_greenup_s_tot[year_idx] = column_counter + adj_gup_s
            adjusted_s_greenup_e_tot[year_idx] = column_counter + adj_gup_e
        else:
            adjusted_ss, adjusted_se = result
            adjusted_s_greenup_s_tot[year_idx] = \
                column_counter + s_greenup_s.astype(np.int16)
            adjusted_s_greenup_e_tot[year_idx] = \
                column_counter + s_greenup_e.astype(np.int16)

        adjusted_ss_tot[year_idx] = column_counter + adjusted_ss
        adjusted_se_tot[year_idx] = column_counter + adjusted_se
        dorm_len_1_ad[year_idx]   = column_counter + dorm_len_1
        dorm_len_2_ad[year_idx]   = column_counter + dorm_len_2
        ini_len_ad[year_idx]      = column_counter + ini_len
        dev_len_ad[year_idx]      = column_counter + dev_len
        mid_len_ad[year_idx]      = column_counter + mid_len

        column_counter += num_days

    adjusted_ss_tot          = np.concatenate(adjusted_ss_tot).ravel().astype(np.int16)
    adjusted_se_tot          = np.concatenate(adjusted_se_tot).ravel().astype(np.int16)
    adjusted_s_greenup_s_tot = np.concatenate(adjusted_s_greenup_s_tot).ravel().astype(np.int16)
    adjusted_s_greenup_e_tot = np.concatenate(adjusted_s_greenup_e_tot).ravel().astype(np.int16)
    dorm_len_1_ad            = np.concatenate(dorm_len_1_ad).ravel().astype(np.int16)
    dorm_len_2_ad            = np.concatenate(dorm_len_2_ad).ravel().astype(np.int16)
    ini_len_ad               = np.concatenate(ini_len_ad).ravel().astype(np.int16)
    dev_len_ad               = np.concatenate(dev_len_ad).ravel().astype(np.int16)
    mid_len_ad               = np.concatenate(mid_len_ad).ravel().astype(np.int16)

    def rep(arr):
        return np.concatenate(
            list(itertools.repeat(arr, len(years_range)))
        ).ravel()

    type_rep  = rep(type_arr)
    kc_ini    = rep(kc_ini).astype(np.float16)
    kc_mid    = rep(kc_mid).astype(np.float16)
    kc_end    = rep(kc_end).astype(np.float16)
    # kc_dorm   = rep(kc_dorm).astype(np.float16)
    lai_ini   = rep(lai_ini).astype(np.float16)
    lai_mid   = rep(lai_mid).astype(np.float16)
    lai_end   = rep(lai_end).astype(np.float16)
    # lai_dorm  = rep(lai_dorm).astype(np.float16)
    fc_ini    = rep(fc_ini).astype(np.float16)
    fc_mid    = rep(fc_mid).astype(np.float16)
    fc_end    = rep(fc_end).astype(np.float16)
    # fc_dorm   = rep(fc_dorm).astype(np.float16)
    RD1       = rep(RD1).astype(np.float16)
    RD2       = rep(RD2).astype(np.float16)
    L1        = rep(L1).astype(np.int16)
    L2        = rep(L2).astype(np.int16)
    L3        = rep(L3).astype(np.int16)
    L4        = rep(L4).astype(np.int16)
    if kc_calc == 2:
        # kcmax_ini = rep(kcmax_ini).astype(np.float16)
        # kcmax_mid = rep(kcmax_mid).astype(np.float16)
        # kcmax_end = rep(kcmax_end).astype(np.float16)
        kc_max = rep(kc_max).astype(np.float16)
        kc_dorm   = rep(kc_dorm).astype(np.float16)
        lai_dorm  = rep(lai_dorm).astype(np.float16)
        fc_dorm   = rep(fc_dorm).astype(np.float16)

    size = len(years_range) * n_crops

    # =========================================================================
    # Step 6 — Preallocate output arrays
    # =========================================================================
    n_cols            = int(np.max(adjusted_se_tot))
    kc_year_output    = np.zeros((size, n_cols), dtype=np.float16)
    kcmax_year_output = np.zeros((size, n_cols), dtype=np.float16)
    drd_year_output   = np.zeros((size, n_cols), dtype=np.float16)
    lai_year_output   = np.zeros((size, n_cols), dtype=np.float16)
    fc_year_output    = np.zeros((size, n_cols), dtype=np.float16)

    # =========================================================================
    # Step 7 — first_active_stage per pixel
    # =========================================================================
    stage_lens         = np.stack([L1, L2, L3, L4], axis=1)
    first_active_stage = np.array([
        next((i for i, l in enumerate(row) if l > 0), 3)
        for row in stage_lens
    ])

    # =========================================================================
    # Kc_max will be the the same across the season as the upper bound of atmospheric demand
    # =========================================================================
    if kc_calc == 2:
        for idx in range(size):
            start = adjusted_ss_tot[idx]
            end = adjusted_se_tot[idx]
            kcmax_year_output[idx, start:end] = kc_max[idx]
    # =========================================================================
    # Stage 0 — Dormancy
    # =========================================================================
    for idx in range(size):
        if kc_calc == 1:         
            continue
        if type_rep[idx] not in ('P', 'PE'):
            continue
        if first_active_stage[idx] >= 2:
            continue
        start = adjusted_ss_tot[idx]
        end   = dorm_len_1_ad[idx]
        if start >= end:
            continue
        kc_year_output[idx,  start:end] = kc_dorm[idx]
        lai_year_output[idx, start:end] = lai_dorm[idx]
        fc_year_output[idx,  start:end] = fc_dorm[idx]
        # if kc_calc == 2:
        #     kcmax_year_output[idx, start:end] = kcmax_ini[idx]

    # =========================================================================
    # Stage 1 — Dormancy transition to budbreak
    # =========================================================================
    for idx in range(size):
        if kc_calc == 1:          
            continue
        if type_rep[idx] not in ('P', 'PE'):
            continue
        if first_active_stage[idx] >= 2:
            continue
        start  = dorm_len_1_ad[idx]
        end    = adjusted_s_greenup_s_tot[idx]
        length = end - start
        if length <= 0:
            continue
        kc_vals  = np.linspace(kc_dorm[idx],  kc_ini[idx],  length)
        lai_vals = np.linspace(lai_dorm[idx], lai_ini[idx], length)
        fc_vals  = np.linspace(fc_dorm[idx],  fc_ini[idx],  length)
        if not safe_assign(kc_year_output,  idx, start, end, kc_vals):
            print(f"[Kc  Truncated S1] idx={idx}"); continue
        if not safe_assign(lai_year_output, idx, start, end, lai_vals):
            print(f"[LAI Truncated S1] idx={idx}"); continue
        if not safe_assign(fc_year_output,  idx, start, end, fc_vals):
            print(f"[FC  Truncated S1] idx={idx}"); continue
        # if kc_calc == 2:
        #     kcmax_year_output[idx, start:end] = kcmax_ini[idx]

    # =========================================================================
    # Stage 2 — Initial phase
    # =========================================================================
    for idx in range(size):
        if first_active_stage[idx] > 0:
            continue
        start = (adjusted_s_greenup_s_tot[idx]
                 if type_rep[idx] in ('P', 'PE')
                 else adjusted_ss_tot[idx])
        end   = ini_len_ad[idx]
        if start >= end:
            continue
        kc_year_output[idx,  start:end] = kc_ini[idx]
        lai_year_output[idx, start:end] = lai_ini[idx]
        fc_year_output[idx,  start:end] = fc_ini[idx]
        # if kc_calc == 2:
        #     kcmax_year_output[idx, start:end] = kcmax_ini[idx]

    # =========================================================================
    # Stage 3 — Development phase
    # =========================================================================
    for idx in range(size):
        if first_active_stage[idx] > 1:
            continue
        start  = ini_len_ad[idx]
        end    = dev_len_ad[idx]
        length = end - start
        if length <= 0:
            continue
        kc_vals  = np.linspace(kc_ini[idx],  kc_mid[idx],  length)
        lai_vals = np.linspace(lai_ini[idx], lai_mid[idx], length)
        fc_vals  = np.linspace(fc_ini[idx],  fc_mid[idx],  length)
        if not safe_assign(kc_year_output,  idx, start, end, kc_vals):
            print(f"[Kc  Truncated S3] idx={idx}"); continue
        if not safe_assign(lai_year_output, idx, start, end, lai_vals):
            print(f"[LAI Truncated S3] idx={idx}"); continue
        if not safe_assign(fc_year_output,  idx, start, end, fc_vals):
            print(f"[FC  Truncated S3] idx={idx}"); continue
        # if kc_calc == 2:
        #     kcmax_vals = np.linspace(kcmax_ini[idx], kcmax_mid[idx], length)
        #     if not safe_assign(kcmax_year_output, idx, start, end, kcmax_vals):
        #         print(f"[Kcmax Truncated S3] idx={idx}"); continue

    # =========================================================================
    # Stage 4 — Mid phase
    # =========================================================================
    for idx in range(size):
        start = dev_len_ad[idx]
        end   = mid_len_ad[idx]
        if start >= end:
            continue
        if start - 1 >= kc_year_output.shape[1]:
            continue
        if first_active_stage[idx] >= 2:
            kc_mid_val    = kc_mid[idx]
            lai_mid_val   = lai_mid[idx]
            fc_mid_val    = fc_mid[idx]
            # kcmax_mid_val = kcmax_mid[idx] if kc_calc == 2 else 0.0
        else:
            kc_mid_val    = kc_year_output[idx,  start - 1]
            lai_mid_val   = lai_year_output[idx, start - 1]
            fc_mid_val    = fc_year_output[idx,  start - 1]
            # kcmax_mid_val = (kcmax_year_output[idx, start - 1]
            #                  if kc_calc == 2 else 0.0)
        kc_year_output[idx,  start:end] = kc_mid_val
        lai_year_output[idx, start:end] = lai_mid_val
        fc_year_output[idx,  start:end] = fc_mid_val
        # if kc_calc == 2:
        #     kcmax_year_output[idx, start:end] = kcmax_mid_val

    # =========================================================================
    # Stage 5 — Late phase
    # =========================================================================
    for idx in range(size):
        start = mid_len_ad[idx]
        end   = (adjusted_se_tot[idx]
                 if type_rep[idx] == 'S'
                 else adjusted_s_greenup_e_tot[idx])
        if start >= end:
            continue
        if start - 1 >= kc_year_output.shape[1]:
            continue
        length  = end - start
        prev_kc = kc_year_output[idx, start - 1]
        if prev_kc == 0 or np.isnan(prev_kc):
            kc_start_val    = kc_mid[idx]
            lai_start_val   = lai_mid[idx]
            fc_start_val    = fc_mid[idx]
            # kcmax_start_val = kcmax_mid[idx] if kc_calc == 2 else 0.0
        else:
            kc_start_val    = prev_kc
            lai_start_val   = lai_year_output[idx, start - 1]
            fc_start_val    = fc_year_output[idx,  start - 1]
            # kcmax_start_val = (kcmax_year_output[idx, start - 1]
            #                    if kc_calc == 2 else 0.0)
        kc_vals  = np.linspace(kc_start_val,  kc_end[idx],  length)
        lai_vals = np.linspace(lai_start_val, lai_end[idx], length)
        fc_vals  = np.linspace(fc_start_val,  fc_end[idx],  length)
        if not safe_assign(kc_year_output,  idx, start, end, kc_vals):
            print(f"[Kc  Truncated S5] idx={idx}"); continue
        if not safe_assign(lai_year_output, idx, start, end, lai_vals):
            print(f"[LAI Truncated S5] idx={idx}"); continue
        if not safe_assign(fc_year_output,  idx, start, end, fc_vals):
            print(f"[FC  Truncated S5] idx={idx}"); continue
        # if kc_calc == 2:
        #     kcmax_vals = np.linspace(kcmax_start_val, kcmax_end[idx], length)
        #     if not safe_assign(kcmax_year_output, idx, start, end, kcmax_vals):
        #         print(f"[Kcmax Truncated S5] idx={idx}"); continue

    # =========================================================================
    # Stage 6 — Return to dormancy
    # =========================================================================
    for idx in range(size):
        if kc_calc == 1:         
            continue
        if return_2_dorm:
            if type_rep[idx] not in ('P', 'PE'):
                continue
            if first_active_stage[idx] >= 2:
                continue
            start = adjusted_s_greenup_e_tot[idx]
            end   = adjusted_se_tot[idx]
            if start >= end:
                continue
            if start - 1 >= kc_year_output.shape[1]:
                continue
            if type_rep[idx] == 'P':
                kc_year_output[idx,  start:end] = kc_dorm[idx]
                lai_year_output[idx, start:end] = lai_dorm[idx]
                fc_year_output[idx,  start:end] = fc_dorm[idx]
                # if kc_calc == 2:
                #     kcmax_year_output[idx, start:end] = kcmax_ini[idx]
            else:  # PE
                length   = end - start
                kc_vals  = np.linspace(
                    kc_year_output[idx,  start-1], kc_dorm[idx],  length+1)[1:]
                lai_vals = np.linspace(
                    lai_year_output[idx, start-1], lai_dorm[idx], length+1)[1:]
                fc_vals  = np.linspace(
                    fc_year_output[idx,  start-1], fc_dorm[idx],  length+1)[1:]
                if not safe_assign(kc_year_output,  idx, start, end, kc_vals):
                    print(f"[Kc  Truncated S6] idx={idx}"); continue
                if not safe_assign(lai_year_output, idx, start, end, lai_vals):
                    print(f"[LAI Truncated S6] idx={idx}"); continue
                if not safe_assign(fc_year_output,  idx, start, end, fc_vals):
                    print(f"[FC  Truncated S6] idx={idx}"); continue
                # if kc_calc == 2:
                #     kcmax_vals = np.linspace(
                #         kcmax_year_output[idx, start-1], kcmax_ini[idx],
                #         length+1)[1:]
                #     if not safe_assign(kcmax_year_output, idx, start, end,
                #                        kcmax_vals):
                #         print(f"[Kcmax Truncated S6] idx={idx}"); continue
        else:
            continue
    # =========================================================================
    # drd — Daily Rooting Depth
    # =========================================================================

    # Stage 1: Initial value at season/greenup start
    for idx in range(size):
        col_idx = (adjusted_s_greenup_s_tot[idx]
                   if type_rep[idx] in ('P', 'PE')
                   else adjusted_ss_tot[idx])
        if col_idx >= drd_year_output.shape[1]:
            continue
        drd_year_output[idx, col_idx] = (Zrmin
                                          if type_rep[idx] == 'S'
                                          else RD2[idx])

    # Stage 2: Development phase
    for idx in range(size):
        if first_active_stage[idx] > 1:
            continue
        start = (adjusted_s_greenup_s_tot[idx]
                 if type_rep[idx] in ('P', 'PE')
                 else adjusted_ss_tot[idx])
        end              = dev_len_ad[idx]
        dev_phase_length = end - start
        if dev_phase_length <= 0:
            continue
        t = np.arange(1, dev_phase_length + 1) / dev_phase_length
        if type_rep[idx] == 'S':
            vals = (Zrmin + (RD1[idx] - Zrmin) * t if mode == 2
                    else Zrmin + (RD2[idx] - Zrmin) * t)
        else:
            vals = np.full(dev_phase_length, RD2[idx])
        safe_assign(drd_year_output, idx, start, end, vals)

    # Stage 3: Constant rooting depth through mid and late season
    for idx in range(size):
        if first_active_stage[idx] >= 2:
            start = (adjusted_s_greenup_s_tot[idx]
                     if type_rep[idx] in ('P', 'PE')
                     else adjusted_ss_tot[idx])
        else:
            start = dev_len_ad[idx]
        end = (adjusted_s_greenup_e_tot[idx]
               if type_rep[idx] in ('P', 'PE')
               else adjusted_se_tot[idx])
        if start >= end:
            continue
        val = (RD1[idx] if (type_rep[idx] == 'S' and mode == 2)
               else RD2[idx])
        drd_year_output[idx, start:end] = val

    # Stage 4: Dormancy period
    for idx in range(size):
        if type_rep[idx] not in ('P', 'PE'):
            continue
        if first_active_stage[idx] >= 2:
            continue
        s1 = adjusted_ss_tot[idx]
        e1 = adjusted_s_greenup_s_tot[idx]
        if s1 < e1:
            drd_year_output[idx, s1:e1] = RD2[idx]
        s2 = adjusted_s_greenup_e_tot[idx]
        e2 = adjusted_se_tot[idx]
        if s2 < e2:
            drd_year_output[idx, s2:e2] = RD2[idx]

    # =========================================================================
    # Step 8 — Build output DataFrames and 3D arrays
    # =========================================================================
    raster_len = df_unique_raster['raster_value'].shape[0]
    kc_len     = kc_year_output.shape[0]
    chunk_size = raster_len
    num_chunks = kc_len // chunk_size

    def make_df(arr):
        return pd.DataFrame(arr[:chunk_size],
                            index=df_unique_raster['raster_value'],
                            columns=range(arr.shape[1]))

    kc_output    = make_df(kc_year_output)
    kcmax_output = make_df(kcmax_year_output)
    lai_output   = make_df(lai_year_output)
    fc_output    = make_df(fc_year_output)
    drd_output   = make_df(drd_year_output)

    for chunk_idx in range(1, num_chunks):
        s = chunk_idx * chunk_size
        e = s + chunk_size
        kc_output    = kc_output.mask(kc_output == 0,
                                       kc_year_output[s:e])
        kcmax_output = kcmax_output.mask(kcmax_output == 0,
                                          kcmax_year_output[s:e])
        lai_output   = lai_output.mask(lai_output == 0,
                                        lai_year_output[s:e])
        fc_output    = fc_output.mask(fc_output == 0,
                                       fc_year_output[s:e])
        drd_output   = drd_output.mask(drd_output == 0,
                                        drd_year_output[s:e])

    num_days  = kc_output.shape[1]
    df_coords = df_final[['raster_value', 'geometry']].copy()
    df_coords['lat'] = df_coords['geometry'].apply(lambda p: p.y)
    df_coords['lon'] = df_coords['geometry'].apply(lambda p: p.x)
    df_coords = df_coords.drop(columns=['geometry'])

    for df in [kc_output, kcmax_output, lai_output,
               fc_output, drd_output, df_coords]:
        df = df.apply(pd.to_numeric, downcast='float')

    import dask.dataframe as dd

    def to_dd(df):
        return dd.from_pandas(df, npartitions=10)

    kc_dd    = to_dd(kc_output)
    kcmax_dd = to_dd(kcmax_output)
    lai_dd   = to_dd(lai_output)
    fc_dd    = to_dd(fc_output)
    drd_dd   = to_dd(drd_output)
    coord_dd = to_dd(df_coords)
    coord_dd['original_order'] = coord_dd.index

    def merge_dd(data_dd):
        return (data_dd
                .merge(coord_dd, left_index=True,
                       right_on='raster_value', how='right')
                .set_index('original_order')
                .compute()
                .sort_index())

    kc_m    = merge_dd(kc_dd)
    kcmax_m = merge_dd(kcmax_dd)
    lai_m   = merge_dd(lai_dd)
    fc_m    = merge_dd(fc_dd)
    drd_m   = merge_dd(drd_dd)

    unique_lat = sorted(kc_m['lat'].unique())
    unique_lon = sorted(kc_m['lon'].unique())
    lat_to_idx = {la: i for i, la in enumerate(unique_lat)}
    lon_to_idx = {lo: i for i, lo in enumerate(unique_lon)}
    lat_size   = len(unique_lat)
    lon_size   = len(unique_lon)

    kc_3d    = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)
    kcmax_3d = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)
    lai_3d   = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)
    fc_3d    = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)
    drd_3d   = np.zeros((num_days, lat_size, lon_size), dtype=np.float16)

    lat_idx  = kc_m['lat'].map(lat_to_idx).values.astype(int)
    lon_idx  = kc_m['lon'].map(lon_to_idx).values.astype(int)
    day_cols = list(range(num_days))

    kc_v    = kc_m[day_cols].values
    kcmax_v = kcmax_m[day_cols].values
    lai_v   = lai_m[day_cols].values
    fc_v    = fc_m[day_cols].values
    drd_v   = drd_m[day_cols].values

    for day in range(num_days):
        kc_3d[day,    lat_idx, lon_idx] = kc_v[:,    day].astype(np.float16)
        kcmax_3d[day, lat_idx, lon_idx] = kcmax_v[:, day].astype(np.float16)
        lai_3d[day,   lat_idx, lon_idx] = lai_v[:,   day].astype(np.float16)
        fc_3d[day,    lat_idx, lon_idx] = fc_v[:,    day].astype(np.float16)
        drd_3d[day,   lat_idx, lon_idx] = drd_v[:,   day].astype(np.float16)

    coords_xr = {'day': np.arange(num_days),
                 'lat': unique_lat, 'lon': unique_lon}
    dims_3d   = ['day', 'lat', 'lon']

    kc_xr    = xr.DataArray(kc_3d,    dims=dims_3d, coords=coords_xr)
    kcmax_xr = xr.DataArray(kcmax_3d, dims=dims_3d, coords=coords_xr)
    lai_xr   = xr.DataArray(lai_3d,   dims=dims_3d, coords=coords_xr)
    fc_xr    = xr.DataArray(fc_3d,    dims=dims_3d, coords=coords_xr)
    drd_xr   = xr.DataArray(drd_3d,   dims=dims_3d, coords=coords_xr)
    DF_xr    = xr.DataArray(DF, dims=['lat', 'lon'],
                             coords={'lat': unique_lat, 'lon': unique_lon})

    final_dataset = xr.Dataset({
        'kc': kc_xr, 'kcmax': kcmax_xr,
        'lai': lai_xr, 'fc': fc_xr,
        'drd': drd_xr, 'DF': DF_xr
    })

    # =========================================================================
    # Masking — keep only days within the specified date window
    # (unchanged from original)
    # =========================================================================
    def date_to_doy(year, month, day):
        date_obj = date(year, month, day)
        return date_obj.timetuple().tm_yday

    num_days_total = final_dataset.dims['day']
    mask           = np.zeros(num_days_total, dtype=bool)
    day_counter    = 0

    for year_idx, year in enumerate(years_range):
        year_days = days_in_years[year_idx]
        start_doy = date_to_doy(year, mask_start_date[0], mask_start_date[1])
        end_doy   = date_to_doy(year, mask_end_date[0],   mask_end_date[1])

        if start_doy <= end_doy:
            mask[day_counter + start_doy - 1: day_counter + end_doy] = True
        else:
            mask[day_counter + start_doy - 1: day_counter + year_days] = True
            mask[day_counter:                  day_counter + end_doy]  = True

        day_counter += year_days

    valid_day_indices = np.where(mask)[0]
    masked_dataset    = final_dataset.isel(day=valid_day_indices)
    masked_dataset    = masked_dataset.assign_coords(
        day=np.arange(len(valid_day_indices))
    )

    masked_dataset.attrs['mask_start_date']      = (
        f"{mask_start_date[0]:02d}-{mask_start_date[1]:02d}")
    masked_dataset.attrs['mask_end_date']        = (
        f"{mask_end_date[0]:02d}-{mask_end_date[1]:02d}")
    masked_dataset.attrs['masking_applied']      = True
    masked_dataset.attrs['years_processed']      = (
        f"{min(years_range)}-{max(years_range)}")
    masked_dataset.attrs['masking_description']  = (
        f"Data extracted from "
        f"{mask_start_date[0]:02d}-{mask_start_date[1]:02d} "
        f"to {mask_end_date[0]:02d}-{mask_end_date[1]:02d} each year")
    masked_dataset.attrs['original_total_days']  = num_days_total
    masked_dataset.attrs['masked_total_days']    = len(valid_day_indices)

    return masked_dataset, valid_day_indices