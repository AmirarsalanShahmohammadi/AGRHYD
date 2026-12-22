import logging

class OutputHandler:
    def __init__(self, config_handler, **kwargs):
        """
        Initialize with a ConfigHandler instance.
        
        Args:
            config_handler: Instance of ConfigHandler containing all configuration
            kwargs: May include crop_name and other optional params
        """
        if not hasattr(config_handler, 'get_output_dirs'):
            raise TypeError("Input must be a ConfigHandler instance")
            
        self.config_handler = config_handler
        self.default_crop_name = kwargs.get('crop_name')
        self._validate_output_dirs()
    
    def _validate_output_dirs(self):
        """Verify all required output directories are configured"""
        required_dirs = [
            'deficit_out_dir', 'percolation_out_dir', 'Ks_out_dir',
            'E_out_dir', 'ET_out_dir', 'Tr_out_dir',
            'water_blue_out_dir', 'water_green_out_dir', 'ireq_out_dir',
            'EWreq_out_dir', 'season_tp_out_dir', 'final_smtop_out_dir', 'final_sm_out_dir', 'kc_out_dir'
        ]
        
        output_dirs = self.config_handler.get_output_dirs()
        missing = [d for d in required_dirs if d not in output_dirs]
        if missing:
            raise ValueError(f"Missing output directories in config: {missing}")
    
    def save_outputs(self, data_dict, flattened_lat, flattened_lon, date_list, fun,
                   dataname, analysis_mode, kctype, kc_calc_mode, ET0_method, init_date=None,
                   crop_name=None, n_ensemble=1):
        """
        Save outputs with complete metadata and proper units.
        
        Args:
            data_dict: Dictionary of {variable_key: data_array}
            init_date: Optional initialization date for forecast data (e.g., '0501', '1101')
            n_ensemble: Number of ensemble members (default: 1 for non-ensemble data)
            crop_name: Optional (uses default from init if None)
            Other parameters as needed for file naming
        """
        # Use provided crop_name or fall back to default
        effective_crop_name = crop_name if crop_name is not None else self.default_crop_name
        
        output_dirs = self.config_handler.get_output_dirs()
        
        # Variables to save, from config 'outputs.save_variables' (None = save everything)
        save_flags = self.config_handler.get_config_dict().get('outputs', {}).get('save_variables')
        if save_flags is not None:
            for var_key, flag in save_flags.items():
                if flag and var_key not in data_dict:
                    logging.warning(f"'{var_key}' is switched on in save_variables but was not computed in this run (check kc_calc / irri)")
        
        # Mapping between data_dict keys and output directory keys with proper units which are used for variables attributes inside the output file
        var_mapping = {
            'deficit': ('deficit_out_dir', 'mm', 'Water deficit in root zone'),
            'percolation': ('percolation_out_dir', 'mm/day', 'Deep water percolation'),
            'rtzn_recharge': ('percolation_out_dir', 'mm/day', 'Root zone water recharge'),
            'ks_daily': ('Ks_out_dir', '[-]', 'Water stress coefficient'),
            'E_bare': ('E_out_dir', 'mm/day', 'Soil evaporation'),
            'ET': ('ET_out_dir', 'mm/day', 'Evapotranspiration'),
            'Tr': ('Tr_out_dir', 'mm/day', 'Transpiration'),
            'water_blue': ('water_blue_out_dir', 'mm/day', 'Blue water'),
            'water_green': ('water_green_out_dir', 'mm/day', 'Green water'),
            'ireq': ('ireq_out_dir', 'mm/day', 'Irrigation requirements'),
            'ewreq': ('EWreq_out_dir', 'mm/day', 'Extra water requirements'),
            'p_season': ('season_tp_out_dir', 'mm/day', 'Total precipitation'),
            'final_wc_top': ('final_smtop_out_dir', 'mm', 'Topsoil available water content for evaporation'),
            'total_sm_top': ('final_smtop_out_dir', 'm³/m³', 'Topsoil total soil moisture'),
            'final_wc_sub': ('final_sm_out_dir', 'm³/m³', 'Subsoil (root zone) available water content for transpiration'),
            'total_sm_sub': ('final_sm_out_dir', 'm³/m³', 'Subsoil (root zone) total soil moisture'),
            'kc_values': ('kc_out_dir', '[-]', 'crop coefficient')
        }
        
        for var_key, data in data_dict.items():
            if save_flags is not None and not save_flags.get(var_key, False):
                continue  # not selected in config
            if var_key in var_mapping:
                dir_key, units, long_name = var_mapping[var_key]
                self._save_single_output(
                    data=data,
                    output_dir=output_dirs[dir_key],
                    var_key=var_key,
                    units=units,
                    long_name=long_name,
                    flattened_lat=flattened_lat,
                    flattened_lon=flattened_lon,
                    date_list=date_list,
                    fun=fun,
                    crop_name=effective_crop_name,
                    dataname=dataname,
                    analysis_mode=analysis_mode,
                    kctype=kctype,
                    kc_calc_mode=kc_calc_mode,
                    ET0_method = ET0_method,
                    init_date=init_date,
                    n_ensemble=n_ensemble
                )
    
    def _save_single_output(self, data, output_dir, var_key, units, long_name,
                          flattened_lat, flattened_lon, date_list, fun,
                          crop_name, dataname, analysis_mode, kctype, kc_calc_mode, 
                          ET0_method, init_date, n_ensemble):
        """Save a single output file with proper metadata"""
        # Standardized variable names which are used inside the output file as varaible name and for naming convention of the output file
        var_names = {
            'deficit': 'DEF',
            'percolation': 'PERC',
            'ks_daily': 'KS',
            'E_bare': 'E',
            'ET': 'ET',
            'water_blue': 'WAT_B',
            'water_green': 'WAT_G',
            'Tr': 'TR',
            'ireq': 'IREQ',
            'ewreq': 'EWREQ',
            'p_season': 'TP',
            'final_wc_top': 'WCtp',
            'total_sm_top': 'SMtp',
            'final_wc_sub': 'WCrz',
            'total_sm_sub': 'SMrz',
            'rtzn_recharge': 'RZ_RCG',
            'kc_values': 'KC'
        }
        
        # Package naming parameters
        naming_params = {
            'crop_name': crop_name,
            'dataname': dataname,
            'analysis_mode': analysis_mode,
            'kctype': kctype,
            'kc_calc_mode': kc_calc_mode,
            'ET0_method': ET0_method
        }
        
        fun.create_yearly_netcdf_files(
            data=data,
            date=date_list,
            output_dir=output_dir,
            var_name=var_names.get(var_key, var_key),
            long_name=long_name,
            units=units,
            lat=flattened_lat,
            lon=flattened_lon,
            n_ensemble=n_ensemble,
            init_date=init_date,
            **naming_params
        )