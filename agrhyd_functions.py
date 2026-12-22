"""
Utility functions for AGRHYD model
Contains helper functions for NetCDF I/O, data processing, and ET0 calculations
"""
import os
import glob
import xarray as xr
import rasterio
import numpy as np
import json
import logging
from datetime import datetime, timedelta
from dask.diagnostics import ProgressBar
import pandas as pd


# Configure logging if not already configured
if not logging.getLogger().hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
# ================================================================================================================================================    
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
# ================================================================================================================================================    
def read_netcdf_file_ratoa(work_dir):
    """
    Read the first NetCDF file found in a directory.
    Used to extract the coordinates of the area of interest
    (e.g. from a tmean file) for the Ra TOA calculation.
    
    Args:
        work_dir: Path to the directory containing NetCDF files
    
    Returns:
        tuple: (ds, vars, file_path)
            ds: xarray Dataset of the first NetCDF file
            vars: List of data variable names in the dataset
            file_path: Full path of the file that was read
    
    Raises:
        FileNotFoundError: If no NetCDF file is found in work_dir
    """
    file_pattern = os.path.join(work_dir, "*.nc")
    files = glob.glob(file_pattern)
    if files:
        logging.info(f"Reading file: {files[0]}")
        ds = xr.open_dataset(files[0])
        vars = list(ds.data_vars.keys())
        return ds, vars, files[0]
    else:
        raise FileNotFoundError(f"No NetCDF file found in {work_dir}")
    
def read_netcdf_files(work_dir, year=None, param=None, dataname=None):
    """
    Read NetCDF files from directory based on year or parameter pattern.
    
    Args:
        work_dir: Directory containing NetCDF files
        year: Year to filter files (optional)
        param: Parameter pattern to match (optional)
        dataname: Data source name for pattern matching (default: 'SPHERE')
    
    Returns:
        tuple: (dataset, variable_list, filepath)
    """
    if year is not None and param is None:
        file_pattern = os.path.join(work_dir, f"*{year}*.nc")
        files = glob.glob(file_pattern)
        if files:
            logging.info(f"Reading file for year {year} in {work_dir}")
            ds = xr.open_dataset(files[0])
            vars = list(ds.data_vars.keys())
            return ds, vars, files[0]
        else:
            raise FileNotFoundError(f"No NetCDF files found for year {year} in {work_dir}")
    elif year is None and param is not None:
        files = glob.glob(os.path.join(work_dir, f"{dataname}_{param}*.nc"))
        if files:
            logging.info(f"Reading files in {work_dir}")
            ds = xr.open_dataset(files[0])
            vars = list(ds.data_vars.keys())
            return ds, vars, files[0]
        else:
            raise FileNotFoundError(f"No NetCDF files found in {work_dir}")
    else:
        raise ValueError("Invalid arguments: Either specify a year or a pattern, but not both.")

def read_netcdf_single_file(work_dir, year=None, param=None, dataname=None, time_dim="time", rf=None):
    """
    Read a single NetCDF file containing all years; optionally slice one year.

    Returns:
        tuple: (dataset, variable_list, filepath)  -- same as read_netcdf_files
    """
    suffix = f"_rf{rf:04d}" if rf is not None else ""
    if dataname is not None and param is not None:
        pattern = f"{dataname}_{param}*.nc"
    else:
        pattern = f"*{suffix}.nc"

    files = sorted(glob.glob(os.path.join(work_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No NetCDF files matching '{pattern}' in {work_dir}")
    if len(files) > 1:
        logging.warning(f"{len(files)} files match '{pattern}' in {work_dir}; using {files[0]}")

    logging.info(f"Reading single multi-year file {files[0]}")
    ds = xr.open_dataset(files[0])

    if year is not None:
        ds = ds.sel({time_dim: slice(f"{year}-01-01", f"{year}-12-31")})
        if ds.sizes[time_dim] == 0:
            raise ValueError(f"Year {year} not found in {files[0]}")

    return ds, list(ds.data_vars.keys()), files[0]
    
def read_netcdf_files_fore(work_dir, year=None, param=None, initdate=None):
    """
    Read forecast NetCDF files with initialization date.
    
    Args:
        work_dir: Directory containing NetCDF files
        year: Year to filter files
        param: Parameter pattern (optional)
        initdate: Initialization date string (e.g., '0501')
    
    Returns:
        tuple: (dataset, variable_list, filepath)
    """
    if year is not None and param is None:
        file_pattern = os.path.join(work_dir, f"*_{year}{initdate}*.nc")
        files = glob.glob(file_pattern)
        if files:
            logging.info(f"Reading file for year {year} in {work_dir}")
            ds = xr.open_dataset(files[0])
            vars = list(ds.data_vars.keys())
            return ds, vars, files[0]
        else:
            raise FileNotFoundError(f"No NetCDF files found for year {year} in {work_dir}")
# ================================================================================================================================================
def get_first_float_var(dataset):
    """
    Get the first float variable name from an xarray dataset.
    
    Args:
        dataset: xarray Dataset
    
    Returns:
        str: Name of first float variable, or None if not found
    """
    for var in dataset.data_vars:
        if dataset[var].dtype == 'float32' or dataset[var].dtype == 'float64':
            return var
    return None
# ================================================================================================================================================
def find_coord(dataarray, possible_names):
        """
        Find coordinate in dataarray from list of possible names.
        
        Args:
            dataarray: xarray DataArray
            possible_names: List of possible coordinate names
        
        Returns:
            numpy.ndarray: Coordinate values
        
        Raises:
            ValueError: If none of the coordinate names are found
         """
        for name in possible_names:
            if name in dataarray.coords:
                return dataarray[name].values
        raise ValueError(f"None of the coordinate names {possible_names} found in the dataarray.")
# ================================================================================================================================================
def flatten_dataarray(dataarray):
    """
    Flatten a 3D dataarray (time, lat, lon) to 2D (time, pixels).
    
    Args:
        dataarray: xarray DataArray with time, lat, lon dimensions
    
    Returns:
        tuple: (flattened_data, flattened_lat, flattened_lon)
    """
    possible_lat_names = ['lat', 'latitude', 'latitudes']
    possible_lon_names = ['lon', 'longitude', 'longitudes']

    lat = find_coord(dataarray, possible_lat_names)
    lon = find_coord(dataarray, possible_lon_names)

    flattened_lat = lat.flatten()
    flattened_lon = lon.flatten()
    flattened_data = dataarray.values.reshape(dataarray.time.size, -1)

    return flattened_data, flattened_lat, flattened_lon
# ================================================================================================================================================
def extract_raster_data(raster_path):
    """
    Extract raster values with their corresponding lat/lon coordinates.
    
    Args:
        raster_path (str): Path to the raster file
    
    Returns:
        dict: Dictionary containing:
            - 'values': 2D numpy array of raster values
            - 'lats': 2D numpy array of latitudes
            - 'lons': 2D numpy array of longitudes
            - 'metadata': Dictionary of raster metadata
    """
    with rasterio.open(raster_path) as src:
        # Read the raster data (it should be one band)
        data = src.read(1)
        
        # Get the transform
        transform = src.transform
        
        # Get the dimensions
        height, width = src.shape
        
        # Generate coordinate arrays
        rows, cols = np.indices((height, width))
        lons, lats = transform * (cols, rows)
        
        # Prepare metadata
        metadata = {
            'crs': str(src.crs),
            'transform': transform,
            'width': width,
            'height': height,
            'nodata': src.nodata,
            'dtype': str(data.dtype)
        }
        
        return {
            'values': data,
            'lats': lats,
            'lons': lons,
            'metadata': metadata
        }
# ================================================================================================================================================
def is_leap_year(year):
    """
    Check if a year is a leap year.
    
    Args:
        year: Year as integer
    
    Returns:
        bool: True if leap year, False otherwise
    """
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
# ================================================================================================================================================
def adjust_for_leap_years_kcmode1(year, ss, se, days_in_years, year_idx, years_range):
    """
    Adjust start and end dates for leap years when Kc_mode = 1 which is used for global analysis when kc is climate variable.
    
    Args:
        year: Current year
        ss: Season start day of year
        se: Season end day of year
        days_in_years: List of days in each year
        year_idx: Index of current year
        years_range: Range of years being processed
    
    Returns:
        tuple: (adjusted_ss, adjusted_se)
    """
    if np.isscalar(ss) and np.isscalar(se):
        # Scalar condition (existing logic)
        if is_leap_year(year):
            if ss > 59:  # Day 60 is February 29 in a leap year
                ss += 1
            if se > 59 and se <= 366:
                se += 1
        # Check if se crosses into the next year
        if se > days_in_years[year_idx]:
            # Calculate the number of days into the next year
            days_into_next_year = se - days_in_years[year_idx]
            if year_idx + 1 < len(days_in_years):  # Check if there's a next year
                if is_leap_year(years_range[year_idx + 1]):
                    # Adjust se if the next year is a leap year and crosses February 29
                    if days_into_next_year > 59:  # After February 28 in the next year
                        se += 1
            else:
                # If there's no next year, cap se at the end of the current year
                se = days_in_years[year_idx]
    
    else:
        # Array condition (new logic for vectorized operations)
        ss = np.array(ss)
        se = np.array(se)
        
        # Adjust for leap year: vectorized approach
        leap_year_adjust = np.vectorize(is_leap_year)(year)
        if leap_year_adjust:  # Only adjust if it's a leap year
            ss = np.where(ss > 59, ss + 1, ss)  # Adjust ss if after February 28
            se = np.where((se > 59) & (se <= 366), se + 1, se)  # Adjust se

        # Check if se crosses into the next year
        se = np.where(se > days_in_years[year_idx], days_in_years[year_idx] + (se - days_in_years[year_idx]), se)  # Cap se at the year's end

        # If se crosses into the next year, adjust for the next year
        days_into_next_year = np.maximum(0, se - days_in_years[year_idx])
        if year_idx + 1 < len(days_in_years):
            # Adjust for leap year if the next year is a leap year
            leap_year_next_adjust = np.vectorize(is_leap_year)(years_range[year_idx + 1])
            se = np.where((days_into_next_year > 59) & leap_year_next_adjust, se + 1, se)

    return ss, se
# ================================================================================================================================================
def calculate_day_index(year_idx, day_of_year, days_in_years):
    """
    Calculate the cumulative day index across multiple years.
    
    Args:
        year_idx: Index of the year
        day_of_year: Day within the year
        days_in_years: List of days in each year
    
    Returns:
        int: Cumulative day index
    """
    total_days_up_to_start_year = np.sum(days_in_years[:year_idx])
    return total_days_up_to_start_year + day_of_year
# ================================================================================================================================================
def calculate_day_index_1(year_idx, day_of_year, days_in_years):
    """
    Calculate the last day of the previous year.
    
    Args:
        year_idx: Index of the current year
        days_in_years: List of days in each year
    
    Returns:
        int: Last day index of previous year
    """
    last_day_of_the_previous_year = np.sum(days_in_years[:year_idx]-1)
    return last_day_of_the_previous_year
# ===============================================================================================================================================
def read_parameters(file_path):
    """
    Read parameters from a text file.
    
    Args:
        file_path: Path to parameter file
    
    Returns:
        dict: Dictionary of parameters
    """
    params = {}
    # Parameters that should be integers
    int_params = {'L1', 'L2', 'L3', 'L4', 'ss', 'se', 'type'}
    
    with open(file_path, 'r') as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                key, value = line.strip().split(": ")
                try:
                    if key in int_params:
                        params[key] = int(float(value))  # Convert to int
                    else:
                        params[key] = float(value)
                except ValueError:
                    params[key] = value
    return params
# ================================================================================================================================================
def get_time_values(ds) -> np.ndarray:
    """Return ds.time.values as datetime64[ns], handling cftime objects."""
    values = ds.time.values
    if values.dtype == object:
        values = np.array([
            pd.Timestamp(t.year, t.month, t.day, t.hour, t.minute, t.second)
            for t in values
        ], dtype="datetime64[ns]")
    return values
# ================================================================================================================================================
def create_yearly_netcdf_files(data, date, output_dir, var_name, long_name, units, 
                             lat, lon, init_date=None, n_ensemble=1, **naming_params):
    """
    Create a NetCDF file for each year with complete naming parameters.
    Handles both single realization and ensemble data.
    
    Parameters:
    - data: numpy.ndarray of shape (n_ensemble, time, lat, lon) for ensemble data
            or (time, lat, lon) for single realization
    - date: list of datetime objects
    - output_dir: directory to save files
    - var_name: variable name in NetCDF
    - long_name: descriptive name
    - units: measurement units
    - lat: latitude values
    - lon: longitude values
    - n_ensemble: number of ensemble members (default: 1)
    - naming_params: dictionary containing:
        - crop_name: name of crop
        - dataname: data source name
        - analysis_mode: rainfed/irrigation
        - kctype: kcclimate/kclocal
        - kc_calc_mode: calculation mode
        - ET0_method: ET0 calculation method
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert data to float32 if needed
    if data.dtype != np.float32 and data.dtype != np.float64:
        data = data.astype(np.float32)
    
    # Create dataset based on whether we have ensemble data
    if n_ensemble > 1:
        # Ensemble data: shape (n_ensemble, time, lat, lon)
        ds = xr.Dataset(
            {var_name: (["ensemble", "time", "lat", "lon"], data)},
            coords={
                "ensemble": np.arange(n_ensemble),
                "time": date,
                "lat": lat,
                "lon": lon,
            }
        )
        ds['ensemble'].attrs["long_name"] = "Ensemble member index"
        ds['ensemble'].attrs["description"] = "Index of ensemble member from input climate data"
    else:
        # Single realization: shape (time, lat, lon)
        ds = xr.Dataset(
            {var_name: (["time", "lat", "lon"], data)},
            coords={
                "time": date,
                "lat": lat,
                "lon": lon,
            }
        )
    
    # Add variable attributes
    ds[var_name].attrs["long_name"] = long_name
    ds[var_name].attrs["units"] = units
    
    # Add global attributes
    ds.attrs['creation_date'] = str(pd.Timestamp.now())

    if n_ensemble > 1:
        ds.attrs['ensemble_description'] = 'Ensemble members from input precipitation and ET0 data'
        ds.attrs['n_ensemble_members'] = n_ensemble
    ds.attrs['crop'] = naming_params.get('crop_name', 'unknown')
    ds.attrs['analysis_mode'] = naming_params.get('analysis_mode', 'unknown')
    ds.attrs['kc_type'] = naming_params.get('kctype', 'unknown')
    ds.attrs['kc_calculation_mode'] = naming_params.get('kc_calc_mode', 'unknown')
    ds.attrs['ET0_method'] = naming_params.get('ET0_method', 'unknown')

    # Group by year and save
    for year, yearly_data in ds.groupby("time.year"):
        if init_date:
            output_file = os.path.join(
                output_dir, 
                f"{naming_params['dataname']}_{var_name}_"
                f"{naming_params['crop_name']}_"
                f"{naming_params['analysis_mode']}_"
                f"{naming_params['kctype']}_"
                f"{naming_params['kc_calc_mode']}_"
                f"{naming_params['ET0_method']}_"
                f"{year}{init_date}.nc"
            )
        else:
            output_file = os.path.join(
                output_dir, 
                f"{naming_params['dataname']}_{var_name}_"
                f"{naming_params['crop_name']}_"
                f"{naming_params['analysis_mode']}_"
                f"{naming_params['kctype']}_"
                f"{naming_params['kc_calc_mode']}_"
                f"{naming_params['ET0_method']}_"
                f"{year}.nc"
            )
        # Add compression when saving
        if n_ensemble > 1:
            encoding = {var_name: {'zlib': True, 'complevel': 4, 'dtype': 'float32'}}
        else:
            encoding = {var_name: {'zlib': True, 'complevel': 4}}
        
        yearly_data.to_netcdf(output_file, encoding=encoding)
        logging.info(f"Saved {output_file} (ensemble members: {n_ensemble})")
# ================================================================================================================================================
def Ra(j, lat):
    """
    Calculate extraterrestrial radiation at top of atmosphere (FAO-56, Eq. 21)
    for a single day of year and latitude, assuming a non-leap year (365 days).
    
    Args:
        j: Day of year (1-365)
        lat: Latitude in decimal degrees (scalar or array)
    
    Returns:
        float or array: Extraterrestrial radiation Ra [MJ m-2 day-1]
    """
    lat_rad = np.deg2rad(lat)
    sol_dec = 0.409 * np.sin((2 * np.pi / 365) * j - 1.39)
    ssh_angle = np.arccos(-np.tan(lat_rad) * np.tan(sol_dec))
    ird = 1 + 0.033 * np.cos((2 * np.pi / 365) * j)
    arg1 = 24 * 60 / np.pi
    arg2 = ssh_angle * np.sin(lat_rad) * np.sin(sol_dec)
    arg3 = np.cos(lat_rad) * np.cos(sol_dec) * np.sin(ssh_angle)
    return arg1 * 0.0820 * ird * (arg2 + arg3)
# ================================================================================================================================================
def calculate_Ra_leap(days, latitudes):
    """
    Calculate extraterrestrial radiation at top of atmosphere (FAO-56, Eq. 21)
    for all days of a leap year (366 days) and all latitudes, using numpy broadcasting.
    
    Args:
        days: 1-D numpy array of days of year (1-366)
        latitudes: 1-D numpy array of latitudes in decimal degrees
    
    Returns:
        numpy.ndarray: Ra [MJ m-2 day-1] with shape (len(days), len(latitudes))
    """
    lat_rad = np.deg2rad(latitudes)
    sol_dec = 0.409 * np.sin((2 * np.pi / 366) * days[:, None] - 1.39)  # The calculation of the solar declination angle
    ssh_angle = np.arccos(-np.tan(lat_rad) * np.tan(sol_dec))
    ird = 1 + 0.033 * np.cos((2 * np.pi / 366) * days[:, None]) # The calculation of the inverse relative distance between the Earth and the Sun
    arg1 = 24 * 60 / np.pi
    arg2 = ssh_angle * np.sin(lat_rad) * np.sin(sol_dec)
    arg3 = np.cos(lat_rad) * np.cos(sol_dec) * np.sin(ssh_angle)
    return arg1 * 0.0820 * ird * (arg2 + arg3)
# ================================================================================================================================================
def calculate_Ra(days, latitudes):
    """
    Calculate extraterrestrial radiation at top of atmosphere (FAO-56, Eq. 21)
    for all days of a non-leap year (365 days) and all latitudes, using numpy broadcasting.
    
    Args:
        days: 1-D numpy array of days of year (1-365)
        latitudes: 1-D numpy array of latitudes in decimal degrees
    
    Returns:
        numpy.ndarray: Ra [MJ m-2 day-1] with shape (len(days), len(latitudes))
    """
    lat_rad = np.deg2rad(latitudes)
    sol_dec = 0.409 * np.sin((2 * np.pi / 365) * days[:, None] - 1.39)  # The calculation of the solar declination angle
    ssh_angle = np.arccos(-np.tan(lat_rad) * np.tan(sol_dec))
    ird = 1 + 0.033 * np.cos((2 * np.pi / 365) * days[:, None]) # The calculation of the inverse relative distance between the Earth and the Sun
    arg1 = 24 * 60 / np.pi
    arg2 = ssh_angle * np.sin(lat_rad) * np.sin(sol_dec)
    arg3 = np.cos(lat_rad) * np.cos(sol_dec) * np.sin(ssh_angle)
    return arg1 * 0.0820 * ird * (arg2 + arg3)
# ================================================================================================================================================
def read_RaTOA_netcdf(work_dir, dataname):
    """
    Read the Ra TOA NetCDF files produced by AGRHYD_RaTOA.py.
    
    Args:
        work_dir: Directory containing the Ra TOA files
        dataname: Datasource name used in the file names
    
    Returns:
        tuple: (datasets, file_vars, all_files)
            datasets: List of xarray Datasets [non-leap, leap]
            file_vars: Dict mapping each file path to its variable names
            all_files: List of file paths [non-leap, leap]
    
    Raises:
        FileNotFoundError: If either Ra TOA file is missing
    """
    all_files = [
        os.path.join(work_dir, f'{dataname}_ratoa.nc'),       # non-leap (365 days)
        os.path.join(work_dir, f'{dataname}_ratoa_leap.nc'),  # leap (366 days)
    ]

    missing = [f for f in all_files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"Ra TOA file(s) not found: {missing}. Run AGRHYD_RaTOA.py first.")

    datasets = []
    file_vars = {}
    for file in all_files:
        logging.info(f"Reading RaTOA file: {file}")
        ds = xr.open_dataset(file)
        datasets.append(ds)
        file_vars[file] = list(ds.data_vars.keys())

    return datasets, file_vars, all_files
# ================================================================================================================================================
def HS_ET0_vectorized(kh, tmin, tmax, tmean, Ra):
    """
    Vectorized Hargreaves-Samani ET0 computation.
    
    Args:
        kh: Hargreaves coefficient
        tmin: Minimum temperature (°C)
        tmax: Maximum temperature (°C)
        tmean: Mean temperature (°C)
        Ra: Extraterrestrial radiation (MJ/m²/day)
    
    Returns:
        numpy.ndarray: ET0 values (mm/day)
    """
    return kh * (tmean + 17.8) * np.sqrt(tmax - tmin) * 0.408 * Ra
# ================================================================================================================================================
def penman_monteith(T_min,T_max,T_mean,T_dew,solar_rad,wind_speed_2m,altitude):
    """
    Calculate reference evapotranspiration using FAO-56 Penman-Monteith equation.
    
    Args:
        T_min: Minimum temperature (°C)
        T_max: Maximum temperature (°C)
        T_mean: Mean temperature (°C)
        T_dew: Dew point temperature (°C)
        solar_rad: Solar radiation (MJ/m²/day)
        wind_speed_2m: Wind speed at 2m height (m/s)
        altitude: Elevation above sea level (m)
    
    Returns:
        tuple: (ET0 in mm/day, minimum relative humidity in %)
    """
    T_avg = T_mean
    atm_pressure = 101.3 * ((293 - 0.0065 * altitude) / 293)**5.26 # Can be also obtained from weather station
    
    # specific heat at cosntant pressure
    Cp = 0.001013; # Approx. 0.001013 for average atmospheric conditions
    
    # ratio molecular weight of water vapour/dry air 
    epsilon =  0.622
    
    # latent heat of vaporization
    Lambda = 2.45  

    # psychrometric constant  
    gamma = (Cp * atm_pressure) / (epsilon * Lambda) # Approx. 0.000665

    ##### Air humidity and vapor pressure
    # slope of saturation vapour pressure curve
    delta = 4098 * (0.6108 * np.exp(17.27 * T_avg / (T_avg  + 237.3))) / (T_avg  + 237.3)**2      # Eq. 13, //FAO-56
    # saturation vapour pressure for the min and max air temperature
    e_temp_max = 0.6108 * np.exp(17.27 * T_max / (T_max + 237.3)) # Eq. 11, //FAO-56
    e_temp_min = 0.6108 * np.exp(17.27 * T_min / (T_min + 237.3))
    # saturation vapour pressure as the mean 
    e_saturation = (e_temp_max + e_temp_min) / 2                 # Eq. 12, //FAO-56
    # actual vapour pressure using dew point temperature
    e_actual = 0.6108 * np.exp(17.27 * T_dew / (T_dew + 237.3))  # Eq. 14, //FAO-56
    # min relative humidity (useful for Kcmax and Kcb calculation)
    RH_min = 100 * (e_actual/e_temp_min)

    # Soil heat flux density
    soil_heat_flux = 0 # Eq. 42, FAO-56 G = 0 for daily time steps  [MJ/m2/day]

    # ETo calculation
    ET = (0.408 * delta * (solar_rad - soil_heat_flux) + gamma * (900 / (T_avg  + 273)) * wind_speed_2m * (e_saturation - e_actual)) / (delta + gamma * (1 + 0.34 * wind_speed_2m))
    return np.round(ET,2), RH_min
# ================================================================================================================================================
