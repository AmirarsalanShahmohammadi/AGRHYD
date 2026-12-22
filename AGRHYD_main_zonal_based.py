"""
AGRHYD Main Script - Zonal-Based Kc (kc_mode=2)
Processes historical climate data with spatially-variable crop coefficients
Supports both single Kc (kc_calc=1) and dual Kc (kc_calc=2) methods
"""

import os
import sys
import glob
import xarray as xr
import numpy as np
import json
import logging
from datetime import datetime, timedelta
from dask.diagnostics import ProgressBar
import pandas as pd
import agrhyd_crop as cm
import gc
from config_handler import ConfigHandler
from output_handler import OutputHandler
import agrhyd_functions as fun

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

def main():
    """Main execution function for zonal-based Kc processing"""
    
    logging.info("="*80)
    logging.info("AGRHYD MODEL - ZONAL-BASED KC MODE")
    logging.info("="*80)
    
    # Initialize configuration
    model_dir = os.path.dirname(os.path.abspath(__file__))
    # Check for custom config path (e.g., from single point runner)
    config_path = os.environ.get('AGRHYD_CONFIG_PATH')
    if config_path is None:
        # Default to standard config
        config_path = os.path.join(model_dir, 'config.json')
    else:
        logging.info(f"Using custom config from environment variable")
    
    logging.info(f"Config file: {config_path}")
    
    config = ConfigHandler(config_path)

    # Load configuration
    config.load_config(force=True)
    work_dirs = config.get_work_dirs()
    params = config.get_simulation_params()
    analysis_mode = config.get_analysis_mode()
    kctype = 'kclocal'
    kc_calc_mode = config.get_kc_calc_mode()


    # Unpack work directories
    work_dir_P = work_dirs['work_dir_P']
    work_dir_ET0 = work_dirs['work_dir_ET0']
    work_dir_tetfc = work_dirs['work_dir_tetfc']
    work_dir_tetcrt = work_dirs['work_dir_tetcrt']
    work_dir_tetwp = work_dirs['work_dir_tetwp']
    work_dir_tetsat = work_dirs['work_dir_tetsat']
    work_dir_s_c_content = work_dirs['work_dir_s_c_content']

    # Unpack simulation parameters
    years_range = params['years_range']
    kc_calc = params['kc_calc']
    ET0_method = params['ET0_method']
    mode = params['irri']
    interception = params['interception']
    dataname = params['dataname']
    crops = params['crops']
    return_2_dorm = params['return_2_dorm']
    kc_val_local = params['kc_val_local']
    raster_kc_val_local = params['raster_kc_val_local']
    name_suffix = params['name_suffix']

    
    init_date = None
    n_ensemble = 1

    logging.info(f"Processing years: {years_range[0]} to {years_range[-1]}")
    logging.info(f"Kc calculation method: {'Single Kc' if kc_calc == 1 else 'Dual Kc'}")
    logging.info(f"Analysis mode: {analysis_mode}")
    logging.info(f"Number of crops: {len(crops)}")

    # =================================================================
    # COLLECT P, ET0 FOR ALL YEARS
    # =================================================================
    logging.info("Starting data collection for all years...")
    p_values_all = []
    et0_values_all = []

    for year in years_range:
        logging.info(f"Processing year: {year}")
        
        try:   
            prec_ds, prec_vars, prec_file = fun.read_netcdf_files(work_dir_P, year)
            et0_ds, et0_vars, et0_file = fun.read_netcdf_files(work_dir_ET0, year)
     
            lat = fun.find_coord(prec_ds, ['lat', 'latitude', 'latitudes'])
            lon = fun.find_coord(prec_ds, ['lon', 'longitude', 'longitudes'])

            prec_var = fun.get_first_float_var(prec_ds)
            et0_var = fun.get_first_float_var(et0_ds)

        except FileNotFoundError as e:
            logging.error(e)
            continue

        with ProgressBar():
            p_values = (prec_ds[prec_var].compute().values).astype(np.float16)
            et0_values = (et0_ds[et0_var].compute().values).astype(np.float16)
            
        flattened_lat = lat
        flattened_lon = lon

        p_values_all.append(p_values)
        et0_values_all.append(et0_values)

    # Concatenate all years
    P = np.concatenate(p_values_all, axis=0)
    ET0 = np.concatenate(et0_values_all, axis=0)

    assert P.shape[0] == ET0.shape[0], "Mismatch in number of days between P and ET0 arrays"
    logging.info(f"Total days loaded: {P.shape[0]}")

    # =================================================================
    # LOAD SOIL DATA
    # =================================================================
    logging.info("Loading soil data...")
    
    if kc_calc == 1:  # Single Kc method
        tetfc_ds, tetfc_vars, tetfc_file = fun.read_netcdf_files(work_dir_tetfc, None, 'tetfc', dataname=name_suffix)
        tetcrt_ds, tetcrt_vars, tetcrt_file = fun.read_netcdf_files(work_dir_tetcrt, None, 'tetcrt', dataname=name_suffix)
        tetwp_ds, tetwp_vars, tetwp_file = fun.read_netcdf_files(work_dir_tetwp, None, 'tetwp', dataname=name_suffix)
        tetsat_ds, tetsat_vars, tetsat_file = fun.read_netcdf_files(work_dir_tetsat, None, 'tetsat', dataname=name_suffix)

        tetfc_var = fun.get_first_float_var(tetfc_ds)
        tetcrt_var = fun.get_first_float_var(tetcrt_ds)
        tetwp_var = fun.get_first_float_var(tetwp_ds)
        tetsat_var = fun.get_first_float_var(tetsat_ds)

        tetfc_values = (tetfc_ds[tetfc_var].compute().values).astype(np.float16)
        tetfc_values[tetfc_values == -0.9999] = np.nan

        tetcrt_values = (tetcrt_ds[tetcrt_var].compute().values).astype(np.float16)
        tetcrt_values[tetcrt_values == -0.9999] = np.nan

        tetwp_values = (tetwp_ds[tetwp_var].compute().values).astype(np.float16)
        tetwp_values[tetwp_values == -0.9999] = np.nan

        tetsat_values = (tetsat_ds[tetsat_var].compute().values).astype(np.float16)
        tetsat_values[tetsat_values == -0.9999] = np.nan
        
        x, y = tetfc_values.shape
        
    else:  # Dual Kc method
        tetfc_topsoil05cm_ds, _, _ = fun.read_netcdf_files(work_dir_tetfc, None, 'tetfc_topsoil_05cm', dataname=name_suffix)
        tetfc_subsoil_below05cm_ds, _, _ = fun.read_netcdf_files(work_dir_tetfc, None, 'tetfc_subsoil_below05cm', dataname=name_suffix)
        
        tetcrt_topsoil05cm_ds, _, _ = fun.read_netcdf_files(work_dir_tetcrt, None, 'tetcrt_topsoil_05cm', dataname=name_suffix)
        tetcrt_subsoil_below05cm_ds, _, _ = fun.read_netcdf_files(work_dir_tetcrt, None, 'tetcrt_subsoil_below05cm', dataname=name_suffix)
        
        tetwp_topsoil05cm_ds, _, _ = fun.read_netcdf_files(work_dir_tetwp, None, 'tetwp_topsoil_05cm', dataname=name_suffix)
        tetwp_subsoil_below05cm_ds, _, _ = fun.read_netcdf_files(work_dir_tetwp, None, 'tetwp_subsoil_below05cm', dataname=name_suffix)

        tetsat_topsoil05cm_ds, _, _ = fun.read_netcdf_files(work_dir_tetsat, None, 'tetsat_topsoil_05cm', dataname=name_suffix)
        tetsat_subsoil_below05cm_ds, _, _ = fun.read_netcdf_files(work_dir_tetsat, None, 'tetsat_subsoil_below05cm', dataname=name_suffix)
        
        sandcont_topsoil05cm_ds, _, _ = fun.read_netcdf_files(work_dir_s_c_content, None, 'sand_content%_0-05cm', dataname=name_suffix)
        claycont_topsoil05cm_ds, _, _ = fun.read_netcdf_files(work_dir_s_c_content, None, 'clay_content%_0-05cm', dataname=name_suffix)

        tetfc_topsoil05cm_values = (tetfc_topsoil05cm_ds[fun.get_first_float_var(tetfc_topsoil05cm_ds)].compute().values).astype(np.float16)
        tetfc_topsoil05cm_values[tetfc_topsoil05cm_values == -0.9999] = np.nan

        tetfc_subsoil_below05cm_values = (tetfc_subsoil_below05cm_ds[fun.get_first_float_var(tetfc_subsoil_below05cm_ds)].compute().values).astype(np.float16)
        tetfc_subsoil_below05cm_values[tetfc_subsoil_below05cm_values == -0.9999] = np.nan

        tetcrt_topsoil05cm_values = (tetcrt_topsoil05cm_ds[fun.get_first_float_var(tetcrt_topsoil05cm_ds)].compute().values).astype(np.float16)
        tetcrt_topsoil05cm_values[tetcrt_topsoil05cm_values == -0.9999] = np.nan

        tetcrt_subsoil_below05cm_values = (tetcrt_subsoil_below05cm_ds[fun.get_first_float_var(tetcrt_subsoil_below05cm_ds)].compute().values).astype(np.float16)
        tetcrt_subsoil_below05cm_values[tetcrt_subsoil_below05cm_values == -0.9999] = np.nan

        tetwp_topsoil05cm_values = (tetwp_topsoil05cm_ds[fun.get_first_float_var(tetwp_topsoil05cm_ds)].compute().values).astype(np.float16)
        tetwp_topsoil05cm_values[tetwp_topsoil05cm_values == -0.9999] = np.nan

        tetwp_subsoil_below05cm_values = (tetwp_subsoil_below05cm_ds[fun.get_first_float_var(tetwp_subsoil_below05cm_ds)].compute().values).astype(np.float16)
        tetwp_subsoil_below05cm_values[tetwp_subsoil_below05cm_values == -0.9999] = np.nan

        tetsat_topsoil05cm_values = (tetsat_topsoil05cm_ds[fun.get_first_float_var(tetsat_topsoil05cm_ds)].compute().values).astype(np.float16)
        tetsat_topsoil05cm_values[tetsat_topsoil05cm_values == -0.9999] = np.nan

        tetsat_subsoil_below05cm_values = (tetsat_subsoil_below05cm_ds[fun.get_first_float_var(tetsat_subsoil_below05cm_ds)].compute().values).astype(np.float16)
        tetsat_subsoil_below05cm_values[tetsat_subsoil_below05cm_values == -0.9999] = np.nan

        sandcont_topsoil05cm_values = (sandcont_topsoil05cm_ds[fun.get_first_float_var(sandcont_topsoil05cm_ds)].compute().values).astype(np.float16)
        sandcont_topsoil05cm_values[sandcont_topsoil05cm_values == -0.9999] = np.nan

        claycont_topsoil05cm_values = (claycont_topsoil05cm_ds[fun.get_first_float_var(claycont_topsoil05cm_ds)].compute().values).astype(np.float16)
        claycont_topsoil05cm_values[claycont_topsoil05cm_values == -0.9999] = np.nan
        
        x, y = tetfc_subsoil_below05cm_values.shape

    logging.info(f"Grid dimensions: {x} x {y}")

    # =================================================================
    # ITERATE OVER CROPS
    # =================================================================
    for crop_code in crops:
        if isinstance(crop_code, int):
            crop_name = cm.get_crop_name(crop_code)
        else:
            crop_name = crop_code
            
        logging.info("="*80)
        logging.info(f"Processing crop: {crop_name}")
        logging.info("="*80)
        
        # Process crop phenology data
        raster_path = os.path.join(raster_kc_val_local, f'province.tif')
        netcdf_file = os.path.join(work_dir_P, cm.get_first_file(work_dir_P))
        kc_csv_path = os.path.join(kc_val_local, f'kc_{crop_name}.csv')
        
        if not os.path.exists(kc_csv_path):
            logging.error(f"Kc CSV file not found: {kc_csv_path}")
            continue
        
        logging.info("Processing crop phenology data...")
        crop_phen_ds = cm.process_crop_data(raster_path, netcdf_file, kc_csv_path, mode, kc_calc, years_range, return_2_dorm=return_2_dorm)

        # Extract crop phenology arrays
        kc_day_values = crop_phen_ds['kc'].astype(np.float16)
        kcmax_day_values = crop_phen_ds['kcmax'].astype(np.float16)
        drd_day_values = crop_phen_ds['drd'].astype(np.float16)
        lai_day_values = crop_phen_ds['lai'].astype(np.float16)
        fc_day_values = crop_phen_ds['fc'].astype(np.float16)
        DF = crop_phen_ds['DF'].astype(np.float32)
        
        kc_day_values = kc_day_values.fillna(0)
        drd_day_values = drd_day_values.fillna(0)
        lai_day_values = lai_day_values.fillna(0)
        fc_day_values = fc_day_values.fillna(0)
        
        total_days = kc_day_values.shape[0]
        
        logging.info(f"Total simulation days: {total_days}")

        # Calculate TAW, RAW, TEW, and REW
        if kc_calc == 1:
            TAW_values = 1000 * (tetfc_values[np.newaxis, :, :] - tetwp_values[np.newaxis, :, :]) * drd_day_values
            AWC = tetfc_values - tetwp_values
        else:
            TAW_values = 1000 * (tetfc_subsoil_below05cm_values[np.newaxis, :, :] - tetwp_subsoil_below05cm_values[np.newaxis, :, :]) * drd_day_values
            AWC = tetfc_subsoil_below05cm_values - tetwp_subsoil_below05cm_values
            tew_values = 1000 * (tetfc_topsoil05cm_values - (0.5 * tetwp_topsoil05cm_values)) * 0.05
            
            rew_values_max = np.where(
                sandcont_topsoil05cm_values >= 80,
                20 - 0.15 * sandcont_topsoil05cm_values,
                np.where(
                    claycont_topsoil05cm_values >= 50,
                    11 - 0.06 * claycont_topsoil05cm_values,
                    8 + 0.08 * claycont_topsoil05cm_values
                )
            )
        
        RAW_values = TAW_values * DF

        # Initialize output arrays
        logging.info("Initializing output arrays...")
        
        deficit = np.zeros((total_days, x, y), dtype=np.float16)
        percolation = np.zeros((total_days, x, y), dtype=np.float16)
        ks_daily = np.zeros((total_days, x, y), dtype=np.float32)
        ET = np.zeros((total_days, x, y), dtype=np.float16)
        et0 = np.zeros((total_days, x, y), dtype=np.float16)
        final_wc_sub = np.zeros((total_days, x, y), dtype=np.float16)
        total_sm_rz = np.zeros((total_days, x, y), dtype=np.float16)
        p_season = np.zeros((total_days, x, y), dtype=np.float16)
        INT = np.zeros((total_days, x, y), dtype=np.float32)
        
        if kc_calc == 2:  # Dual Kc specific arrays
            De = np.zeros((total_days, x, y), dtype=np.float32)
            kr = np.zeros((total_days, x, y), dtype=np.float16)
            ke = np.zeros((total_days, x, y), dtype=np.float16)
            E_bare = np.zeros((total_days, x, y), dtype=np.float16)
            Tr = np.zeros((total_days, x, y), dtype=np.float16)   
            final_wc_top = np.zeros((total_days, x, y), dtype=np.float16)
            total_sm_top = np.zeros((total_days, x, y), dtype=np.float16)
            rtzn_recharge = np.zeros((total_days, x, y), dtype=np.float32)
        
        if mode == 2: # Irrigated mode
            ireq = np.zeros((total_days, x, y), dtype=np.float16)
            ewreq = np.zeros((total_days, x, y), dtype=np.float16)
            water_blue = np.zeros((total_days, x, y), dtype=np.float16)
            water_green = np.zeros((total_days, x, y), dtype=np.float16)
        
        date_list = []

        # =================================================================
        # DAILY WATER BALANCE LOOP
        # =================================================================
        logging.info("Starting daily water balance calculations...")
        
        for day in range(kc_day_values.shape[0]):
            if day >= P.shape[0]:
                logging.warning(f"Day {day} exceeds P data range. Stopping.")
                break
            
            if day % 100 == 0:
                logging.info(f"Processing day {day}/{total_days}")

            # Initialize soil moisture on first day or season start
            if day == 0:
                ini_wc_sub = (AWC / 2).copy()
                if kc_calc == 2:
                    ini_wc_top = (tew_values / 2).copy()
            else:
                # Check for season start (kc transitions from 0 to >0)
                mask = (kc_day_values[day].values > 0) & (kc_day_values[day - 1].values == 0)
                ini_wc_sub[mask] = (AWC / 2)[mask]
                if kc_calc == 2:
                    ini_wc_top[mask] = (tew_values / 2)[mask]

            # Get daily climate data
            P_day = P[day, :, :]
            ET0_day = ET0[day, :, :]
            
            # Calculate interception
            if interception == 1:
                INT[day] = 0.2 * lai_day_values[day] * (1 - (1 / (1 + ((fc_day_values[day] * P_day) / (0.2 * lai_day_values[day])))))
                INT[day] = np.where(INT[day] >= 0, INT[day], 0)
                INT[day] = np.nan_to_num(INT[day], nan=0)
            else:
                INT[day] = 0
            
            ET0_day = np.where((ET0_day - INT[day]) < 0, 0, ET0_day - INT[day])
            P_day = np.nan_to_num(P_day, nan=0)
            P_eff = P_day - INT[day]

            # =================================================================
            # WATER BALANCE - SINGLE KC
            # =================================================================
            if kc_calc == 1:
                moisture_state = np.clip((AWC - ini_wc_sub) * 1000 * drd_day_values[day], 0, AWC * 1000 * drd_day_values[day])
                def_or_sur = moisture_state - P_eff
                deficit[day, :, :] = np.where(def_or_sur >= 0, def_or_sur, 0)
                percolation[day, :, :] = np.where(def_or_sur < 0, -def_or_sur, 0)
                
                et0[day, :, :] = ET0_day
                p_season[day, :, :] = P_eff
                
                if mode == 1:  # Rainfed
                    ks_daily[day, :, :] = np.clip(
                        (TAW_values[day] - deficit[day, :, :]) / (TAW_values[day] - RAW_values[day]),
                        0, 1
                    )
                    
                    ET[day, :, :] = np.where(
                        np.isnan(ET0_day), 0,
                        kc_day_values[day] * ks_daily[day, :, :] * ET0_day
                    )
                    ET[day, :, :] = np.where(
                        (AWC == 0) | np.isnan(tetfc_values), 0,
                        ET[day, :, :]
                    )
                    
                    deficit[day, :, :] = np.where(
                        deficit[day, :, :] >= TAW_values[day],
                        TAW_values[day],
                        deficit[day, :, :] + ET[day, :, :]
                    )
                    deficit[day, :, :] = np.clip(deficit[day, :, :], 0, TAW_values[day])
                    deficit[day, :, :] = np.where(
                        (AWC == 0) | np.isnan(tetfc_values), 0,
                        deficit[day, :, :]
                    )
                    
                    final_wc_sub[day, :, :] = np.where(
                        (AWC - (deficit[day, :, :] / (1000 * drd_day_values[day]))) >= 0,
                        AWC - (deficit[day, :, :] / (1000 * drd_day_values[day])),
                        0
                    )
                    final_wc_sub[day, :, :] = np.nan_to_num(final_wc_sub[day, :, :], nan=0.0)
                    total_sm_rz[day, :, :] = tetwp_values + final_wc_sub[day, :, :]
                    ini_wc_sub = final_wc_sub[day, :, :].copy()
                
                elif mode == 2:  # Irrigation
                    ks_daily[day, :, :] = 1
                    
                    ET[day, :, :] = np.where(
                        np.isnan(ET0_day), 0,
                        kc_day_values[day] * ks_daily[day, :, :] * ET0_day
                    )
                    ET[day, :, :] = np.where(
                        (AWC == 0) | np.isnan(tetfc_values), 0,
                        ET[day, :, :]
                    )
                    
                    deficit[day, :, :] = np.where(
                        deficit[day, :, :] >= TAW_values[day],
                        TAW_values[day],
                        deficit[day, :, :] + ET[day, :, :]
                    )
                    deficit[day, :, :] = np.where(
                        (AWC == 0) | np.isnan(tetfc_values), 0,
                        deficit[day, :, :]
                    )
                    deficit[day, :, :] = np.clip(deficit[day, :, :], 0, TAW_values[day])
                    
                    deficit_limit = RAW_values[day]
                    
                    water_blue[day, :, :] = np.where(
                        deficit[day, :, :] - deficit_limit > 0,
                        deficit[day, :, :] - deficit_limit,
                        0
                    )
                    water_blue[day, :, :] = np.clip(water_blue[day, :, :], 0, ET[day, :, :])
                    
                    water_green[day, :, :] = ET[day, :, :] - water_blue[day, :, :]
                    
                    ewreq[day, :, :] = np.where(
                        (deficit[day, :, :] - deficit_limit >= 0) & 
                        (deficit[day, :, :] - deficit_limit >= water_blue[day, :, :]),
                        deficit[day, :, :] - deficit_limit - water_blue[day, :, :],
                        0
                    )
                    
                    ireq[day, :, :] = water_blue[day, :, :] + ewreq[day, :, :]
                    
                    # available water content 
                    final_wc_sub[day, :, :] = np.where(
                        (AWC - ((deficit[day, :, :] - ireq[day, :, :]) / (1000 * drd_day_values[day]))) >= 0,
                        AWC - ((deficit[day, :, :] - ireq[day, :, :]) / (1000 * drd_day_values[day])),
                        0
                    )
                    final_wc_sub[day, :, :] = np.nan_to_num(final_wc_sub[day, :, :], nan=0.0)
                    total_sm_rz[day, :, :] = tetwp_values + final_wc_sub[day, :, :]
                    ini_wc_sub = final_wc_sub[day, :, :].copy()

            # =================================================================
            # WATER BALANCE - DUAL KC
            # =================================================================
            else:  # kc_calc == 2
                # Topsoil water balance
                De_1 = np.clip(tew_values - ini_wc_top, 0, tew_values)
                De[day, :, :] = np.maximum(De_1 - P_eff, 0)
                rtzn_recharge[day, :, :] = np.where(De_1 - P_eff < 0, -(De_1 - P_eff), 0)
                
                et0[day, :, :] = ET0_day
                p_season[day, :, :] = P_eff
                
                if mode == 1:  # Rainfed
                    # Texture-based kr (Amazirh et al. 2021)
                    tet_05 = 0.2 + (0.28 * claycont_topsoil05cm_values/100) - (0.16 * sandcont_topsoil05cm_values/100)
                    PP = np.log(0.5) / np.log(0.5 - 0.5 * np.cos((np.pi * tet_05) / tetsat_topsoil05cm_values))
                    ini_sm_top_m3m3 = (0.5 * tetwp_topsoil05cm_values) + (ini_wc_top / 50)
                    kr[day, :, :] = np.where(
                        ini_sm_top_m3m3 > tetsat_topsoil05cm_values, 1,
                        (0.5 - 0.5 * np.cos((np.pi * ini_sm_top_m3m3) / tetsat_topsoil05cm_values))**PP
                    )
                    
                    ke[day, :, :] = np.minimum(
                        kr[day, :, :] * (kcmax_day_values[day] - kc_day_values[day]),
                        (1 - fc_day_values[day]) * kcmax_day_values[day]
                    )
                    
                    E_bare[day, :, :] = np.where(
                        np.isnan(ET0_day), 0,
                        ke[day, :, :] * ET0_day
                    )
                    E_bare[day, :, :] = np.where(
                        (tew_values == 0) | np.isnan(sandcont_topsoil05cm_values), 0,
                        E_bare[day, :, :]
                    )
                    # E_bare[day, :, :] = E_bare[day, :, :] / (1 - fc_day_values[day])
                    
                    De[day, :, :] = np.clip(De[day, :, :] + (E_bare[day, :, :]/ (1 - fc_day_values[day])), 0, tew_values)
                    # De[day, :, :] = np.clip(De[day, :, :] + E_bare[day, :, :], 0, tew_values)

                    ini_wc_top = np.clip(tew_values - De[day, :, :], 0, tew_values)
                    final_wc_top[day, :, :] = ini_wc_top.copy()
                    total_sm_top[day, :, :] = (0.5 * tetwp_topsoil05cm_values) + (final_wc_top[day, :, :] / 50)
                    
                    # Subsoil water balance
                    moisture_state = np.clip(
                        (AWC - ini_wc_sub) * 1000 * drd_day_values[day],
                        0, AWC * 1000 * drd_day_values[day]
                    )
                    def_or_sur = moisture_state - rtzn_recharge[day, :, :]
                    deficit[day, :, :] = np.where(def_or_sur >= 0, def_or_sur, 0)
                    percolation[day, :, :] = np.where(def_or_sur < 0, -def_or_sur, 0)
                    
                    ks_daily[day, :, :] = np.clip(
                        (TAW_values[day] - deficit[day, :, :]) / (TAW_values[day] - RAW_values[day]),
                        0, 1
                    )
                    
                    Tr[day, :, :] = np.where(
                        np.isnan(ET0_day), 0,
                        kc_day_values[day] * ks_daily[day, :, :] * ET0_day
                    )
                    Tr[day, :, :] = np.where(
                        (tew_values == 0) | np.isnan(sandcont_topsoil05cm_values), 0,
                        Tr[day, :, :]
                    )
                    
                    deficit[day, :, :] = np.where(
                        deficit[day, :, :] >= TAW_values[day],
                        TAW_values[day],
                        deficit[day, :, :] + Tr[day, :, :]
                    )
                    deficit[day, :, :] = np.where(
                        (tew_values == 0) | np.isnan(sandcont_topsoil05cm_values), 0,
                        deficit[day, :, :]
                    )
                    
                    ET[day, :, :] = Tr[day, :, :] + E_bare[day, :, :]
                    
                    final_wc_sub[day, :, :] = np.where(
                        (AWC - (deficit[day, :, :] / (1000 * drd_day_values[day]))) >= 0,
                        AWC - (deficit[day, :, :] / (1000 * drd_day_values[day])),
                        0
                    )
                    # volumetric available water content 
                    final_wc_sub[day, :, :] = np.nan_to_num(final_wc_sub[day, :, :], nan=0.0)
                    # total water content (soil moisture) 
                    total_sm_rz[day, :, :] = tetwp_subsoil_below05cm_values + final_wc_sub[day, :, :]
                    ini_wc_sub = final_wc_sub[day, :, :].copy()
                
                elif mode == 2:  # Irrigation
                    ks_daily[day, :, :] = 1
                    
                    # Texture-based kr
                    tet_05 = 0.2 + (0.28 * claycont_topsoil05cm_values/100) - (0.16 * sandcont_topsoil05cm_values/100)
                    PP = np.log(0.5) / np.log(0.5 - 0.5 * np.cos((np.pi * tet_05) / tetsat_topsoil05cm_values))
                    ini_sm_top_m3m3 = (0.5 * tetwp_topsoil05cm_values) + (ini_wc_top / 50)
                    kr[day, :, :] = np.where(
                        ini_sm_top_m3m3 > tetsat_topsoil05cm_values, 1,
                        (0.5 - 0.5 * np.cos((np.pi * ini_sm_top_m3m3) / tetsat_topsoil05cm_values))**PP
                    )
                    
                    ke[day, :, :] = np.minimum(
                        kr[day, :, :] * (kcmax_day_values[day] - kc_day_values[day]),
                        (1 - fc_day_values[day]) * kcmax_day_values[day]
                    )
                    
                    E_bare[day, :, :] = np.where(
                        np.isnan(ET0_day), 0,
                        ke[day, :, :] * ET0_day
                    )
                    E_bare[day, :, :] = np.where(
                        (tew_values == 0) | np.isnan(sandcont_topsoil05cm_values), 0,
                        E_bare[day, :, :]
                    )
                    # E_bare[day, :, :] = E_bare[day, :, :] / (1 - fc_day_values[day])
                    
                    De[day, :, :] = np.clip(De[day, :, :] + (E_bare[day, :, :]/ (1 - fc_day_values[day])), 0, tew_values)
                    # De[day, :, :] = np.clip(De[day, :, :] + E_bare[day, :, :], 0, tew_values)

                    ini_wc_top = np.clip(tew_values - De[day, :, :], 0, tew_values)
                    final_wc_top[day, :, :] = ini_wc_top.copy()
                    total_sm_top[day, :, :] = (0.5 * tetwp_topsoil05cm_values) + (final_wc_top[day, :, :] / 50)
                    
                    # Subsoil water balance
                    moisture_state = np.clip(
                        (AWC - ini_wc_sub) * 1000 * drd_day_values[day],
                        0, AWC * 1000 * drd_day_values[day]
                    )
                    def_or_sur = moisture_state - rtzn_recharge[day, :, :]
                    deficit[day, :, :] = np.where(def_or_sur >= 0, def_or_sur, 0)
                    percolation[day, :, :] = np.where(def_or_sur < 0, -def_or_sur, 0)
                    
                    Tr[day, :, :] = np.where(
                        np.isnan(ET0_day), 0,
                        kc_day_values[day] * ks_daily[day, :, :] * ET0_day
                    )
                    Tr[day, :, :] = np.where(
                        (tew_values == 0) | np.isnan(sandcont_topsoil05cm_values), 0,
                        Tr[day, :, :]
                    )
                    
                    ET[day, :, :] = Tr[day, :, :] + E_bare[day, :, :]
                    
                    deficit[day, :, :] = np.where(
                        deficit[day, :, :] >= TAW_values[day],
                        TAW_values[day],
                        deficit[day, :, :] + Tr[day, :, :]
                    )
                    deficit[day, :, :] = np.where(
                        (tew_values == 0) | np.isnan(sandcont_topsoil05cm_values), 0,
                        deficit[day, :, :]
                    )
                    
                    deficit_limit = RAW_values[day]
                    
                    # The water provided for Transpiration by irrigation (blue water)
                    water_blue[day, :, :] = np.where(
                        deficit[day, :, :] - deficit_limit > 0,
                        (deficit[day, :, :] - deficit_limit) + De[day, :, :],
                        0
                    )
                    water_blue[day, :, :] = np.clip(water_blue[day, :, :], 0, Tr[day, :, :])
                    
                    # The water provided for Transpiration by precipitation (green water)
                    water_green[day, :, :] = Tr[day, :, :] - water_blue[day, :, :]
                    
                    ewreq[day, :, :] = np.where(
                        (deficit[day, :, :] - deficit_limit >= 0) & 
                        (deficit[day, :, :] - deficit_limit >= water_blue[day, :, :]),
                        deficit[day, :, :] - deficit_limit - water_blue[day, :, :],
                        0
                    )
                    
                    ireq[day, :, :] = water_blue[day, :, :] + ewreq[day, :, :]
                    
                    final_wc_sub[day, :, :] = np.where(
                        (AWC - ((deficit[day, :, :] - ireq[day, :, :]) / (1000 * drd_day_values[day]))) >= 0,
                        AWC - ((deficit[day, :, :] - ireq[day, :, :]) / (1000 * drd_day_values[day])),
                        0
                    )
                    final_wc_sub[day, :, :] = np.nan_to_num(final_wc_sub[day, :, :], nan=0.0)
                    total_sm_rz[day, :, :] = tetwp_subsoil_below05cm_values + final_wc_sub[day, :, :]
                    ini_wc_sub = final_wc_sub[day, :, :].copy()

            # Add date to list
            current_date = datetime(years_range[0], 1, 1) + timedelta(days=day)
            date_list.append(current_date)

        # =================================================================
        # SAVE OUTPUTS
        # =================================================================
        logging.info(f"Saving outputs for {crop_name}...")
        
        # All variables computed in this run; config 'outputs.save_variables' decides which are saved
        data_to_save = {
            "deficit": deficit,
            "percolation": percolation,
            "ks_daily": ks_daily,
            "ET": ET,
            "p_season": p_season,
            "final_wc_sub": final_wc_sub,
            "total_sm_sub": total_sm_rz,
            "kc_values": kc_day_values.values,
        }
        
        if kc_calc == 2:  # Dual Kc variables
            data_to_save.update({
                "E_bare": E_bare,
                "Tr": Tr,
                "final_wc_top": final_wc_top,
                "total_sm_top": total_sm_top,
                "rtzn_recharge": rtzn_recharge,
            })
        
        if mode == 2:  # Irrigated mode variables
            data_to_save.update({
                "ireq": ireq,
                "ewreq": ewreq,
                "water_blue": water_blue,
                "water_green": water_green,
            })
        
        output_handler = OutputHandler(config, crop_name=crop_name)
        output_handler.save_outputs(
            data_dict=data_to_save,
            flattened_lat=flattened_lat,
            flattened_lon=flattened_lon,
            date_list=date_list,
            fun=fun,
            crop_name=crop_name,
            dataname=dataname,
            analysis_mode=analysis_mode,
            kctype=kctype,
            kc_calc_mode=kc_calc_mode,
            ET0_method=ET0_method,
            init_date=init_date,
            n_ensemble=n_ensemble
        )
        
        logging.info(f"Completed processing for {crop_name}")
        
        # Clean up memory
        gc.collect()

    logging.info("="*80)
    logging.info("ALL CROPS PROCESSED SUCCESSFULLY")
    logging.info("="*80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.warning("\n\nExecution interrupted by user (Ctrl+C)")
        sys.exit(1)
    except Exception as e:
        logging.error(f"\n\nUnexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
