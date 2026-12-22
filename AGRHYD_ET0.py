"""
AGRHYD - Reference evapotranspiration (ET0)

Computes daily ET0 for each year in years_range using either:
    HRG : Hargreaves-Samani (needs tmax, tmin, tmean and Ra TOA from AGRHYD_RaTOA.py)
    PM  : FAO-56 Penman-Monteith (needs tmax, tmin, tmean, tdew, wind speed at 2 m,
          net solar radiation and DEM); also saves minimum relative humidity (RHmin)

Input data must be on a regular lat/lon grid (EPSG:4326) with 1-D coordinates.

Run from terminal (directly or via the runner):
    python AGRHYD_ET0.py
The config file is taken from the AGRHYD_CONFIG_PATH environment variable,
otherwise config.json in the same folder as this script is used.
"""

import os
import json
import logging
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar
import agrhyd_functions as fun

# ==================== CONFIGURATION ====================
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(MODEL_DIR, 'config.json')
RA_THRESHOLD = 0.1  # Minimum radiation value [MJ m-2 day-1]; lower values are set to this
# =======================================================

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Possible coordinate names in the input NetCDF files
POSSIBLE_LAT_NAMES = ['lat', 'latitude', 'latitudes']
POSSIBLE_LON_NAMES = ['lon', 'longitude', 'longitudes']


def main():
    # Read the configuration file (custom path from runner, or default)
    config_path = os.environ.get('AGRHYD_CONFIG_PATH', DEFAULT_CONFIG)
    logging.info(f"Config file: {config_path}")
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Get the paths and parameters from the configuration file
    ET0_method = config['ET0_method']
    dataname = config['datasource']
    years_range = range(config['years_range']['s_year'], config['years_range']['e_year'] + 1)

    work_dir_tmax = config['paths']['temperature']['dir_tmax']
    work_dir_tmin = config['paths']['temperature']['dir_tmin']
    work_dir_tmean = config['paths']['temperature']['dir_tmean']
    work_dir_Ra = config['paths']['model_outputs']['dir_RaTOA_out']
    output_dir = config['paths']['model_outputs']['dir_ET0_out']

    if ET0_method not in ('HRG', 'PM'):
        raise ValueError(f"Unknown ET0_method '{ET0_method}'. Use 'HRG' or 'PM'.")

    # Paths needed only for Penman-Monteith
    if ET0_method == 'PM':
        work_dir_tdew = config['paths']['temperature']['dir_tdew']
        work_dir_windspeed = config['paths']['wind']['dir_wind_speed_2m']
        work_dir_Rn = config['paths']['radiation']['dir_net_solar_radiation']
        work_dir_altitude = config['paths']['altitude']['dir_DEM']
        output_dir_RH = config['paths']['model_outputs']['dir_RH_out']
        os.makedirs(output_dir_RH, exist_ok=True)

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    logging.info(f"ET0 method: {ET0_method}")
    logging.info(f"Processing years: {years_range.start} to {years_range.stop - 1}")

    # Initialize extent dictionary (extent of study area)
    extent_dict = {}

    # Process each year
    for year in years_range:
        logging.info(f"Processing year: {year}")
        try:
            # Read datasets using Dask
            tmax_ds, tmax_vars, tmax_file = fun.read_netcdf_files(work_dir_tmax, year)
            tmin_ds, tmin_vars, tmin_file = fun.read_netcdf_files(work_dir_tmin, year)
            tmean_ds, tmean_vars, tmean_file = fun.read_netcdf_files(work_dir_tmean, year)
            if ET0_method == 'PM':
                tdew_ds, tdew_vars, tdew_file = fun.read_netcdf_files(work_dir_tdew, year)
                windspeed_ds, windspeed_vars, windspeed_file = fun.read_netcdf_files(work_dir_windspeed, year)
                dem_ds, dem_vars, dem_file = fun.read_netcdf_files(work_dir_altitude, None, "DEM")

            if ET0_method == 'HRG':
                R_ds, Ra_vars, Ra_file = fun.read_RaTOA_netcdf(work_dir_Ra, dataname)  # Read the RaTOA data ([0] non-leap, [1] leap)
                if fun.is_leap_year(year):
                    R_ds = R_ds[1]
                else:
                    R_ds = R_ds[0]
            elif ET0_method == 'PM':
                R_ds, Ra_vars, Ra_file = fun.read_netcdf_files(work_dir_Rn, year)    # Read the net solar radiation at the surface
                tdew_var = fun.get_first_float_var(tdew_ds)
                windspeed_var = fun.get_first_float_var(windspeed_ds)
                dem_var = fun.get_first_float_var(dem_ds)

            tmax_var = fun.get_first_float_var(tmax_ds)
            tmin_var = fun.get_first_float_var(tmin_ds)
            tmean_var = fun.get_first_float_var(tmean_ds)
            ra_var = fun.get_first_float_var(R_ds)
        except FileNotFoundError as e:
            logging.error(e)
            continue

        # Get latitude and longitude values (regular lat/lon grid, EPSG:4326)
        flattened_lat = np.array(fun.find_coord(tmean_ds, POSSIBLE_LAT_NAMES))
        flattened_lon = np.array(fun.find_coord(tmean_ds, POSSIBLE_LON_NAMES))

        if flattened_lat.ndim != 1 or flattened_lon.ndim != 1:
            raise ValueError("Input data must be on a regular lat/lon grid (EPSG:4326) "
                             "with 1-D coordinates. Regrid rotated-pole data first.")

        with ProgressBar():
            logging.info("Computing tmin values.")
            tmin_values = tmin_ds[tmin_var].compute().values
            logging.info("Computing tmax values.")
            tmax_values = tmax_ds[tmax_var].compute().values
            logging.info("Computing tmean values.")
            tmean_values = tmean_ds[tmean_var].compute().values

            if ET0_method == 'PM':
                logging.info("Computing tdew values.")
                tdew_values = tdew_ds[tdew_var].compute().values
                logging.info("Computing wind speed values.")
                windspeed_values = windspeed_ds[windspeed_var].compute().values
                logging.info("Computing DEM values.")
                dem_values = dem_ds[dem_var].compute().values

            logging.info("Computing Ra values.")
            R_values = R_ds[ra_var].isel(time=slice(0, tmean_ds.time.size)).compute().values

            R_values[R_values < RA_THRESHOLD] = RA_THRESHOLD

        # Ensure shape compatibility
        logging.info("Checking shape compatibility.")
        assert tmin_values.shape == tmean_values.shape, "Shape mismatch for tmin_values"
        assert tmax_values.shape == tmean_values.shape, "Shape mismatch for tmax_values"
        assert R_values.shape[0] == tmean_values.shape[0], "Shape mismatch for R_values"

        if ET0_method == 'HRG':
            # Calculate ET0 using Hargreaves-Samani
            logging.info("Calculating ET0 (Hargreaves-Samani).")
            et0 = fun.HS_ET0_vectorized(
                0.0023,
                tmin_values,
                tmax_values,
                tmean_values,
                R_values
            )
        elif ET0_method == 'PM':
            logging.info("Calculating ET0 (Penman-Monteith).")
            et0, RHmin = fun.penman_monteith(tmin_values, tmax_values, tmean_values, tdew_values,
                                             R_values, windspeed_values, dem_values)

        # Save ET0 for the current year
        logging.info(f"Saving ET0 for year {year}.")
        et0_ds = xr.Dataset(
            {'ET0': (('time', 'latitude', 'longitude'), et0)},
            coords={'latitude': flattened_lat, 'longitude': flattened_lon, 'time': tmean_ds.time}
        )

        # Assign attributes to the Dataset
        et0_ds.attrs["long_name"] = "Hargreaves ET0" if ET0_method == 'HRG' else "Penman-Monteith ET0"
        et0_ds.attrs["units"] = "[mm day-1]"
        et0_ds.attrs["grid_type"] = "rectilinear"  # Specify the grid type
        et0_ds.attrs["Conventions"] = "CF-1.6"  # Following CF conventions
        et0_ds.attrs["grid_mapping"] = "latitude_longitude"
        et0_ds["longitude"].attrs["units"] = "degrees_east"
        et0_ds["latitude"].attrs["units"] = "degrees_north"

        # Add CRS variable to the dataset
        et0_ds['crs'] = xr.DataArray(0, attrs={
            "grid_mapping_name": "latitude_longitude",
            "epsg_code": "4326",  # WGS 84
            "semi_major_axis": 6378137.0,
            "inverse_flattening": 298.257223563,
            "longitude_of_prime_meridian": 0.0
        })

        # Link the CRS to the ET0 variable and assign variable attributes
        et0_ds.ET0.attrs["grid_mapping"] = "crs"
        et0_ds.ET0.attrs["long_name"] = et0_ds.attrs["long_name"]
        et0_ds.ET0.attrs["units"] = "mm day-1"

        et0_file_path = os.path.join(output_dir, f"{dataname}_et0_{ET0_method}_{year}.nc")
        et0_ds.to_netcdf(et0_file_path)
        logging.info(f"ET0 for year {year} saved to {et0_file_path}")

        # Save RHmin for the current year (Penman-Monteith only)
        if ET0_method == 'PM':
            logging.info(f"Saving RHmin for year {year}.")
            RHmin_ds = xr.Dataset(
                {'RHmin': (('time', 'latitude', 'longitude'), RHmin)},
                coords={'latitude': flattened_lat, 'longitude': flattened_lon, 'time': tmean_ds.time}
            )

            RHmin_ds.attrs["long_name"] = "Minimum relative humidity"
            RHmin_ds.attrs["units"] = "[%]"
            RHmin_ds.attrs["grid_type"] = "rectilinear"  # Specify the grid type
            RHmin_ds.attrs["Conventions"] = "CF-1.6"  # Following CF conventions
            RHmin_ds.attrs["grid_mapping"] = "latitude_longitude"
            RHmin_ds["longitude"].attrs["units"] = "degrees_east"
            RHmin_ds["latitude"].attrs["units"] = "degrees_north"

            RHmin_ds['crs'] = xr.DataArray(0, attrs={
                "grid_mapping_name": "latitude_longitude",
                "epsg_code": "4326",  # WGS 84
                "semi_major_axis": 6378137.0,
                "inverse_flattening": 298.257223563,
                "longitude_of_prime_meridian": 0.0
            })

            RHmin_ds.RHmin.attrs["grid_mapping"] = "crs"
            RHmin_ds.RHmin.attrs["long_name"] = "Minimum relative humidity"
            RHmin_ds.RHmin.attrs["units"] = "[%]"

            RHmin_file_path = os.path.join(output_dir_RH, f"{dataname}_RHmin_{ET0_method}_{year}.nc")
            RHmin_ds.to_netcdf(RHmin_file_path)
            logging.info(f"RHmin for year {year} saved to {RHmin_file_path}")

        # Extract and save the extent having in mind that the extent should be taken the edge of the pixels and not the center of them
        # Get the spatial resolution
        lat_res = np.abs(flattened_lat[1] - flattened_lat[0])
        lon_res = np.abs(flattened_lon[1] - flattened_lon[0])
        extent_dict[year] = {
            "min_lat": float(flattened_lat.min() - lat_res / 2),
            "max_lat": float(flattened_lat.max() + lat_res / 2),
            "min_lon": float(flattened_lon.min() - lon_res / 2),
            "max_lon": float(flattened_lon.max() + lon_res / 2)
        }

        # Close input files before the next year
        for ds in [tmax_ds, tmin_ds, tmean_ds, R_ds]:
            ds.close()
        if ET0_method == 'PM':
            for ds in [tdew_ds, windspeed_ds, dem_ds]:
                ds.close()

    # Save the extent dictionary to a JSON file
    extent_file_path = os.path.join(output_dir, f"{dataname}_extent.json")
    with open(extent_file_path, 'w') as f:
        json.dump(extent_dict, f, indent=4)

    logging.info(f"Extents saved to {extent_file_path}")
    logging.info("All ET0 calculations completed.")


if __name__ == "__main__":
    main()