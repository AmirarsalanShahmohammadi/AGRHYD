"""
AGRHYD - Extraterrestrial radiation at top of atmosphere (Ra TOA)

Computes daily Ra (FAO-56, Eq. 21) for every grid cell of the study area and
saves two NetCDF files: one for leap years (366 days) and one for non-leap
years (365 days).

Input data must be on a regular lat/lon grid (EPSG:4326) with 1-D coordinates.

Run from terminal (directly or via the runner):
    python AGRHYD_RaTOA.py
The config file is taken from the AGRHYD_CONFIG_PATH environment variable,
otherwise config.json in the same folder as this script is used.
"""

import os
import json
import logging
import time
import numpy as np
import xarray as xr
import agrhyd_functions as fun

# ==================== CONFIGURATION ====================
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(MODEL_DIR, 'config.json')
# =======================================================

# Set up logging to display messages to the console
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def main():
    # Read the configuration file (custom path from runner, or default)
    config_path = os.environ.get('AGRHYD_CONFIG_PATH', DEFAULT_CONFIG)
    logging.info(f"Config file: {config_path}")
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Get required info from config file
    work_dir_tmean = config['paths']['temperature']['dir_tmean']  # to extract the coordinates of the area of interest. could be any of the input meteorological data.
    output_dir = config['paths']['model_outputs']['dir_RaTOA_out']
    dataname = config['datasource']
    os.makedirs(output_dir, exist_ok=True)

    logging.info(f"Processing the first NetCDF file in {work_dir_tmean}")

    # Start timing to see how long does it take the analysis from here to the end of script
    start_time = time.time()

    # Read the first tmean dataset
    tmean_ds, tmean_vars, tmean_file_path = fun.read_netcdf_file_ratoa(work_dir_tmean)

    # Get latitude and longitude values
    # Define possible names for latitude and longitude that may have been defined in the netcdf file
    possible_lat_names = ['lat', 'latitude', 'latitudes']
    possible_lon_names = ['lon', 'longitude', 'longitudes']
    lat = fun.find_coord(tmean_ds, possible_lat_names)
    lon = fun.find_coord(tmean_ds, possible_lon_names)

    # Extract variable names - to make sure to get the first one that is a float type variable (there might be object also!)
    tmean_var = fun.get_first_float_var(tmean_ds)

    if not tmean_var:  # in case there is no float variable in the file which would be strange!
        raise ValueError("Missing float variable in the dataset")

    # Get latitudes and longitudes (regular lat/lon grid, EPSG:4326)
    latitudes = np.array(lat)
    longitudes = np.array(lon)

    if latitudes.ndim != 1 or longitudes.ndim != 1:
        raise ValueError("Input data must be on a regular lat/lon grid (EPSG:4326) "
                         "with 1-D coordinates. Regrid rotated-pole data first.")

    tmean_ds.close()

    # Days of year for leap and non-leap years
    num_days_leap = 366
    num_days = 365

    days_leap = np.arange(1, num_days_leap + 1)
    days = np.arange(1, num_days + 1)

    # Calculate Ra using numpy broadcasting
    logging.info("Calculating extraterrestrial radiation (Ra).")
    ext_ra_leap = fun.calculate_Ra_leap(days_leap, latitudes)
    ext_ra = fun.calculate_Ra(days, latitudes)

    # ---------------------------------- Leap year dataset ----------------------------------
    # Reshape ext_ra to (time, latitude, longitude)
    ext_ra_reshaped_leap = np.empty((num_days_leap, len(latitudes), len(longitudes)))
    for i in range(len(longitudes)):
        ext_ra_reshaped_leap[:, :, i] = ext_ra_leap

    # Create a DataArray from the computed Ra values (leap)
    ext_ra_da_leap = xr.DataArray(
        ext_ra_reshaped_leap,
        dims=["time", "latitude", "longitude"],
        coords={"time": np.arange(0, num_days_leap), "latitude": latitudes, "longitude": longitudes},
        name="Ra"
    )

    ext_ra_ds_leap = xr.Dataset(
        {"Ra": ext_ra_da_leap},  # Assign DataArray as a variable in the Dataset
        coords={
            "time": ext_ra_da_leap.time,
            "latitude": ext_ra_da_leap.latitude,
            "longitude": ext_ra_da_leap.longitude
        }
    )

    # Add CRS of wgs84(epsg:4326) variable to the dataset
    ext_ra_ds_leap['crs'] = xr.DataArray(0, attrs={
        "grid_mapping_name": "latitude_longitude",
        "long_name": "CRS definition",
        "epsg_code": "4326",  # WGS 84
        "semi_major_axis": 6378137.0,
        "inverse_flattening": 298.257223563,
        "longitude_of_prime_meridian": 0.0
    })

    # Assign attributes to the Dataset
    ext_ra_ds_leap.attrs["long_name"] = "Daily Extraterrestrial radiation at top of atmosphere (leap year)"
    ext_ra_ds_leap.attrs["units"] = "[MJ m-2 day-1]"
    ext_ra_ds_leap.attrs["grid_type"] = "rectilinear"  # Specify the grid type
    ext_ra_ds_leap.attrs["Conventions"] = "CF-1.6"  # Following CF conventions
    ext_ra_ds_leap.attrs["grid_mapping"] = "latitude_longitude"
    ext_ra_ds_leap["longitude"].attrs["units"] = "degrees_east"
    ext_ra_ds_leap["latitude"].attrs["units"] = "degrees_north"
    ext_ra_ds_leap.attrs["crs"] = "EPSG:4326"

    # Link the CRS to the Ra variable
    ext_ra_ds_leap.Ra.attrs["grid_mapping"] = "crs"
    ext_ra_ds_leap.Ra.attrs["long_name"] = "Extraterrestrial Solar Radiation (leap year)"
    ext_ra_ds_leap.Ra.attrs["units"] = "[MJ m-2 day-1]"

    # -------------------------------- Non-leap year dataset --------------------------------
    # Reshape ext_ra to (time, latitude, longitude)
    ext_ra_reshaped = np.empty((num_days, len(latitudes), len(longitudes)))
    for i in range(len(longitudes)):
        ext_ra_reshaped[:, :, i] = ext_ra

    # Create a DataArray from the computed Ra values
    ext_ra_da = xr.DataArray(
        ext_ra_reshaped,
        dims=["time", "latitude", "longitude"],
        coords={"time": np.arange(0, num_days), "latitude": latitudes, "longitude": longitudes},
        name="Ra"
    )

    ext_ra_ds = xr.Dataset(
        {"Ra": ext_ra_da},  # Assign DataArray as a variable in the Dataset
        coords={
            "time": ext_ra_da.time,
            "latitude": ext_ra_da.latitude,
            "longitude": ext_ra_da.longitude
        }
    )

    # Add CRS of wgs84(epsg:4326) variable to the dataset
    ext_ra_ds['crs'] = xr.DataArray(0, attrs={
        "grid_mapping_name": "latitude_longitude",
        "long_name": "CRS definition",
        "epsg_code": "4326",  # WGS 84
        "semi_major_axis": 6378137.0,
        "inverse_flattening": 298.257223563,
        "longitude_of_prime_meridian": 0.0
    })

    # Assign attributes to the Dataset
    ext_ra_ds.attrs["long_name"] = "Daily Extraterrestrial radiation at top of atmosphere"
    ext_ra_ds.attrs["units"] = "[MJ m-2 day-1]"
    ext_ra_ds.attrs["grid_type"] = "rectilinear"  # Specify the grid type
    ext_ra_ds.attrs["Conventions"] = "CF-1.6"  # Following CF conventions
    ext_ra_ds.attrs["grid_mapping"] = "latitude_longitude"
    ext_ra_ds["longitude"].attrs["units"] = "degrees_east"
    ext_ra_ds["latitude"].attrs["units"] = "degrees_north"
    ext_ra_ds.attrs["crs"] = "EPSG:4326"

    # Link the CRS to the Ra variable
    ext_ra_ds.Ra.attrs["grid_mapping"] = "crs"
    ext_ra_ds.Ra.attrs["long_name"] = "Extraterrestrial Solar Radiation"
    ext_ra_ds.Ra.attrs["units"] = "[MJ m-2 day-1]"

    # ------------------------------------- Save outputs -------------------------------------
    output_leap = os.path.join(output_dir, f'{dataname}_ratoa_leap.nc')
    output = os.path.join(output_dir, f'{dataname}_ratoa.nc')

    ext_ra_ds_leap.to_netcdf(output_leap)
    ext_ra_ds.to_netcdf(output)

    logging.info(f"Leap-year Ra saved to {output_leap}")
    logging.info(f"Non-leap-year Ra saved to {output}")

    # End timing
    end_time = time.time()
    logging.info(f"Total execution time: {end_time - start_time:.2f} seconds")


if __name__ == "__main__":
    main()