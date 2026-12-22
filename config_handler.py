import os
import json
from datetime import datetime
import time

class ConfigHandler:
    def __init__(self, config_path):
        self.config_path = config_path
        self.config = None
        self._last_modified = None
        self.load_config()
    
    def load_config(self, force=False):
        """Load or reload the JSON configuration file"""
        current_mtime = os.path.getmtime(self.config_path)

        if force or self._last_modified != current_mtime:
            try:
                with open(self.config_path, 'r') as f:
                    self.config = json.load(f)
                self._last_modified = current_mtime
                print(f"Config reloaded at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            except Exception as e:
                print(f"Error reloading config: {str(e)}")
                if self.config is None:
                    raise  # Only raise if we don't have any config loaded
        return self.config
    
    def auto_reload(self, interval=5):
        """Background auto-reloader (for long-running processes)"""
        while True:
            self.load_config()
            time.sleep(interval)

    def get_config_dict(self, reload=False):
        """Return the raw configuration dictionary"""
        self.load_config(force=reload)
        return self.config
        
    def get_initial_conditions(self, reload=False):
        self.load_config(force=reload)
        # Check if using nested format where there is a section called "initial_conditions" (single point) or flat format (gridded)
        if 'initial_conditions' in self.config:
            return {
                'ini_subsm': self.config['initial_conditions'].get('initial_subsm'),
                'ini_topsm': self.config['initial_conditions'].get('initial_topsm')
            }
        else:
            # Legacy flat format
            return {
                'ini_subsm': self.config.get('initial_subsm'),
                'ini_topsm': self.config.get('initial_topsm')
            }
        
    def get_work_dirs(self, reload=False):
        self.load_config(force=reload)
        return {
            'work_dir_P': self.config['paths']['precipitation'].get('dir_daily_P', ''),
            'work_dir_ET0': self.config['paths']['model_outputs'].get('dir_ET0_out', ''),
            'work_dir_tetfc': self.config['paths']['soil'].get('dir_tetfc', ''),
            'work_dir_tetcrt': self.config['paths']['soil'].get('dir_tetcrt', ''),
            'work_dir_tetwp': self.config['paths']['soil'].get('dir_tetwp', ''),
            'work_dir_tetsat': self.config['paths']['soil'].get('dir_tetsat', ''),
            'work_dir_tetres': self.config['paths']['soil'].get('dir_tetres', ''),
            'work_dir_Ksat': self.config['paths']['soil'].get('dir_Ksat', ''),
            'work_dir_N': self.config['paths']['soil'].get('dir_N', ''),
            'work_dir_ALFA': self.config['paths']['soil'].get('dir_ALFA', ''),
            'work_dir_s_c_content': self.config['paths']['soil'].get('dir_s_c_content', ''),
            'work_dir_initial_smtop': self.config['paths']['soil'].get('dir_initial_smtop', ''),
            'work_dir_initial_smsub': self.config['paths']['soil'].get('dir_initial_smsub', '')
        }
        
    def get_output_dirs(self, reload=False):
        self.load_config(force=reload)
        return {
            'deficit_out_dir': self.config['paths']['model_outputs']['dir_deficit_out'],
            'percolation_out_dir': self.config['paths']['model_outputs']['dir_percolation_out'],
            'Ks_out_dir': self.config['paths']['model_outputs']['dir_ks_out'],
            'ETc_out_dir': self.config['paths']['model_outputs']['dir_ETc_out'],
            'E_out_dir': self.config['paths']['model_outputs']['dir_E_out'],
            'ET_out_dir': self.config['paths']['model_outputs']['dir_ET_out'],
            'water_blue_out_dir': self.config['paths']['model_outputs']['dir_water_blue_out'],
            'water_green_out_dir': self.config['paths']['model_outputs']['dir_water_green_out'],
            'Tr_out_dir': self.config['paths']['model_outputs']['dir_Tr_out'],
            'ireq_out_dir': self.config['paths']['model_outputs']['dir_ireq_out'],
            'EWreq_out_dir': self.config['paths']['model_outputs']['dir_EWreq_out'],
            'season_tp_out_dir': self.config['paths']['model_outputs']['dir_season_tp_out'],
            'final_sm_out_dir': self.config['paths']['model_outputs']['dir_sm_out'],
            'final_smtop_out_dir': self.config['paths']['model_outputs']['dir_smtop_out'],
            'kc_out_dir': self.config['paths']['model_outputs']['dir_kc_out']
        }
        
    def get_simulation_params(self, reload=False):
        self.load_config(force=reload)
        # Get crops paths if they exist, otherwise use empty strings
        crops_paths = self.config.get('paths', {}).get('crops', {})
        return {
            'years_range': range(self.config['years_range']['s_year'], 
                          self.config['years_range']['e_year'] + 1),
            'kc_calc': self.config['kc_calc'],
            'ET0_method': self.config['ET0_method'],
            'irri': self.config['irri'],
            'interception': self.config['interception'],
            'dataname': self.config['datasource'],
            'crops': self.config['crop'],
            'return_2_dorm':self.config['return_2_dorm'],
            'kc_val_local': crops_paths.get('kc_val_local', ''),
            'raster_kc_val_local': crops_paths.get('raster_kc_val_local', ''),
            'name_suffix': self.config['project'],
        }
        
    def get_analysis_mode(self, reload=False):
        self.load_config(force=reload)
        return 'rainfed' if self.config['irri'] == 1 else 'irrigated'
    
    def get_kc_calc_mode(self, reload=False):
        self.load_config(force=reload)
        return 'single' if self.config['kc_calc'] == 1 else 'dual'