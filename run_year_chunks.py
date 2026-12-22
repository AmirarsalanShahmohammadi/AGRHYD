"""
AGRHYD runner

Runs one AGRHYD step for every scenario and year chunk defined below.
Each run is started in a fresh Python process with its own log file.

Steps:
    ratoa : extraterrestrial radiation at top of atmosphere (Ra TOA); year-independent, runs once per scenario
    et0   : reference evapotranspiration (ET0)
    main  : AGRHYD water balance (zonal-based Kc)

Usage (from the model folder):
    python run_year_chunks.py --step ratoa
    python run_year_chunks.py --step et0
    python run_year_chunks.py --step main
    python run_year_chunks.py --help

Note: the runner writes each scenario's settings into the config file before each run,
so after a run the config file holds the settings of the last scenario and year chunk.
"""

import json
import subprocess
import sys
import os
import shutil
import argparse
from datetime import datetime

# ==================== CONFIGURATION ====================

# Year chunks to process: each chunk is (start_year, end_year).
#   - Year-by-year chunks, e.g. (2019, 2019), (2020, 2020), keep memory use low for large datasets.
#   - Range chunks, e.g. (2018, 2022), are needed for crops whose growing season crosses
#     into the next year (e.g. winter wheat), so that the whole season is simulated.
YEAR_CHUNKS = [
    # (2019, 2019),
    # (2020, 2020),
    # (2018, 2022),
    (1991, 1991)
]

# Scenarios: each scenario changes only the config values it lists; all other values
# are taken from the config file.
#   - "name"     : unique label, used in log and summary file names (required)
#   - "RUN_TYPE" : label used in log and summary file names, e.g. "baseline" (required)
#   - any top-level config key (e.g. "kc_calc", "irri", "crop", "ET0_method") overrides the config value
#   - "paths"    : only the listed paths are changed; all other paths stay as in the config
SCENARIOS = [
    {
        "name": "example_irrigated_maize",
        "RUN_TYPE": "baseline",
        "datasource": "SPHERE",
        "ET0_method": "HRG",
        "kc_calc": 2,
        "irri": 2,
        "interception": 1,
        "crop": ["maize"],
        "paths": {
            "precipitation": {
                "dir_daily_P": "data/input/precipitation"
            },
            "model_outputs": {
                "dir_ireq_out": "output/Ireq/example_irrigated_maize"
            }
        }
    },
]

# Paths
# Model folder = folder containing this runner (works wherever the repository is placed)
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(MODEL_DIR, 'config.json')

# Available steps (name: script). Choose one with --step from the terminal.
STEPS = {
    "ratoa": os.path.join(MODEL_DIR, 'AGRHYD_RaTOA.py'),
    "et0":   os.path.join(MODEL_DIR, 'AGRHYD_ET0.py'),
    "main":  os.path.join(MODEL_DIR, 'AGRHYD_main_zonal_based.py'),
}

# Step used when --step is not given
DEFAULT_STEP = "main"

# Log directory
LOG_DIR = os.path.join(MODEL_DIR, 'run_logs')
os.makedirs(LOG_DIR, exist_ok=True)

# What to do when a chunk fails:
#   "ask"      - pause and ask whether to continue (default, for interactive runs)
#   "continue" - log the failure and go to the next chunk (for unattended runs)
#   "stop"     - stop all scenarios at the first failure
ON_FAILURE = "ask"

# ==================== FUNCTIONS ====================
def clear_python_cache():
    """Clear all __pycache__ directories in the model folder to ensure fresh imports"""
    print("Clearing Python cache...")
    cache_cleared = 0

    for root, dirs, files in os.walk(MODEL_DIR):
        if '__pycache__' in dirs:
            cache_dir = os.path.join(root, '__pycache__')
            try:
                shutil.rmtree(cache_dir)
                cache_cleared += 1
                print(f"  Cleared: {cache_dir}")
            except Exception as e:
                print(f"  Warning: Could not clear {cache_dir}: {e}")

    if cache_cleared > 0:
        print(f"[OK] Cleared {cache_cleared} cache directories\n")
    else:
        print("[OK] No cache directories found\n")

def years_text(start_year, end_year, sep="-"):
    """
    Text for a year chunk, used in messages and file names.

    Args:
        start_year: First year of the chunk, or None for year-independent steps (Ra TOA)
        end_year: Last year of the chunk, or None
        sep: Separator between the two years ("-" for messages, "_" for file names)

    Returns:
        str: e.g. "1993-1993", or "no_years" for year-independent steps
    """
    if start_year is None:
        return "no_years"
    return f"{start_year}{sep}{end_year}"

def update_config(start_year, end_year, scenario):
    """
    Write the year range and the scenario settings into the config file.

    Args:
        start_year: First year of the chunk, or None for year-independent steps (Ra TOA)
        end_year: Last year of the chunk, or None
        scenario: Scenario dictionary from SCENARIOS

    Returns:
        bool: True if the config was updated, False otherwise
    """
    try:
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)

        # Update the years_range in config (not for year-independent steps)
        if start_year is not None:
            config['years_range']['s_year'] = start_year
            config['years_range']['e_year'] = end_year

        # Update top-level fields from scenario (everything except runner-only keys and paths)
        runner_only = {'name', 'RUN_TYPE', 'paths'}
        for field, value in scenario.items():
            if field in runner_only:
                continue
            if field not in config:
                print(f"[WARNING] '{field}' is not in the base config - check spelling")
            config[field] = value

        # Deep merge paths - only update what's specified
        if 'paths' in scenario:
            for section, subpaths in scenario['paths'].items():
                if section in config.get('paths', {}):
                    config['paths'][section].update(subpaths)
                else:
                    config['paths'][section] = subpaths

        with open(CONFIG_FILE, 'w') as f:
            json.dump(config, f, indent=2)

        print(f"\n{'='*80}")
        print(f"[OK] Config updated: {years_text(start_year, end_year)}, scenario: {scenario['name']}")
        print(f"{'='*80}\n")
        return True

    except Exception as e:
        print(f"[ERROR] Failed to update config: {str(e)}")
        return False

def run_main_script(chunk_number, start_year, end_year, scenario, step_name):
    """
    Run the selected step script in a fresh Python process.
    Each run is completely independent with automatic memory cleanup.

    Args:
        chunk_number: Index of the year chunk (1-based)
        start_year: First year of the chunk, or None for year-independent steps (Ra TOA)
        end_year: Last year of the chunk, or None
        scenario: Scenario dictionary from SCENARIOS
        step_name: Key of the step in STEPS

    Returns:
        bool: True if the script finished with return code 0, False otherwise
    """
    script = STEPS[step_name]
    data_name = scenario.get("datasource", "data")
    RUN_TYPE = scenario["RUN_TYPE"]
    # Log file name: datasource, run type, step, chunk, years and scenario name
    if start_year is None:
        log_file = os.path.join(LOG_DIR, f'{data_name}_{RUN_TYPE}_{step_name}_{scenario["name"]}.log')
    else:
        log_file = os.path.join(LOG_DIR, f'{data_name}_{RUN_TYPE}_{step_name}_chunk_{chunk_number}_{years_text(start_year, end_year, "_")}_{scenario["name"]}.log')

    print(f"Running step '{step_name}' for {years_text(start_year, end_year)}...")
    print(f"Logging to: {log_file}")

    try:
        with open(log_file, 'w', encoding='utf-8') as log:
            # Write header with project and run type information
            log.write(f"{'='*80}\n")
            log.write(f"Project: {data_name}\n")
            log.write(f"Run Type: {RUN_TYPE}\n")
            log.write(f"Scenario: {scenario['name']}\n")
            log.write(f"Step: {step_name}\n")
            log.write(f"{'='*80}\n")
            log.write(f"Chunk {chunk_number}: Years {years_text(start_year, end_year)}\n")
            log.write(f"Script: {os.path.basename(script)}\n")
            log.write(f"Config: {os.path.basename(CONFIG_FILE)}\n")
            log.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            log.write(f"{'='*80}\n\n")
            log.flush()

            # Run the script - this spawns a completely new Python process
            env = os.environ.copy()
            env['AGRHYD_PROJECT_NAME'] = data_name
            env['AGRHYD_RUN_TYPE'] = RUN_TYPE
            env['PYTHONDONTWRITEBYTECODE'] = '1'
            # Set config path via environment variable
            env['AGRHYD_CONFIG_PATH'] = CONFIG_FILE

            result = subprocess.run(
                [sys.executable, '-B', script],
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=MODEL_DIR,
                env=env
            )

            # Write footer
            log.write(f"\n{'='*80}\n")
            log.write(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            log.write(f"Return code: {result.returncode}\n")
            log.write(f"{'='*80}\n")

        if result.returncode == 0:
            print(f"[SUCCESS] Completed chunk {chunk_number}\n")
            return True
        else:
            print(f"[FAILED] Script returned error code {result.returncode}")
            print(f"  Check log file: {log_file}\n")
            return False

    except Exception as e:
        print(f"[ERROR] Failed to run script: {str(e)}\n")
        return False

def create_summary_report(results, scenario, step_name):
    """
    Write a summary report of all chunks of one scenario.

    Args:
        results: List of result dictionaries of the scenario's chunks
        scenario: Scenario dictionary from SCENARIOS
        step_name: Key of the step in STEPS

    Returns:
        str: Path of the summary file
    """
    data_name = scenario.get("datasource", "data")
    RUN_TYPE = scenario["RUN_TYPE"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = os.path.join(LOG_DIR, f'{data_name}_{RUN_TYPE}_{step_name}_{scenario["name"]}_summary_{timestamp}.txt')

    with open(summary_file, 'w') as f:
        f.write(f"{'='*80}\n")
        f.write(f"SCENARIO SUMMARY: {scenario['name']}\n")
        f.write(f"Project: {data_name}\n")
        f.write(f"Run Type: {RUN_TYPE}\n")
        f.write(f"{'='*80}\n")
        f.write(f"Step: {step_name} ({os.path.basename(STEPS[step_name])})\n")
        f.write(f"Config: {os.path.basename(CONFIG_FILE)}\n")
        f.write(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total chunks: {len(results)}\n")
        f.write(f"Successful: {sum(1 for r in results if r['success'])}\n")
        f.write(f"Failed: {sum(1 for r in results if not r['success'])}\n")
        f.write(f"\n{'='*80}\n")
        f.write(f"CHUNK DETAILS:\n")
        f.write(f"{'='*80}\n\n")

        for r in results:
            status = "[SUCCESS]" if r['success'] else "[FAILED]"
            f.write(f"Chunk {r['chunk']} | {r['scenario']:30s} | {years_text(r['start_year'], r['end_year'])} ... {status}\n")
            if 'elapsed' in r:
                f.write(f"  Elapsed time: {r['elapsed']}\n")
            if not r['success'] and 'error' in r:
                f.write(f"  Error: {r['error']}\n")
            f.write(f"\n")

        f.write(f"{'='*80}\n")

    print(f"\nSummary report saved to: {summary_file}")
    return summary_file

# ==================== MAIN EXECUTION ====================
def main():
    """Main execution function"""
    # Choose the step from the terminal (e.g. python run_year_chunks.py --step et0)
    parser = argparse.ArgumentParser(description="Run an AGRHYD step over year chunks and scenarios")
    parser.add_argument('--step', choices=list(STEPS.keys()), default=DEFAULT_STEP,
                        help=f"Step to run (default: {DEFAULT_STEP})")
    args = parser.parse_args()
    step_name = args.step

    print(f"\n{'='*80}")
    print(f"AGRHYD RUNNER")
    print(f"Scenarios: {[s['name'] for s in SCENARIOS]}")
    print(f"{'='*80}")
    print(f"Config file: {CONFIG_FILE}")
    print(f"Step: {step_name} ({STEPS[step_name]})")
    print(f"Total year chunks: {len(YEAR_CHUNKS)}")
    print(f"Log directory: {LOG_DIR}")
    print(f"{'='*80}\n")

    # Clear Python cache first
    clear_python_cache()

    # Verify files exist
    if not os.path.exists(CONFIG_FILE):
        print(f"[ERROR] Config file not found: {CONFIG_FILE}")
        return

    if not os.path.exists(STEPS[step_name]):
        print(f"[ERROR] Script for step '{step_name}' not found: {STEPS[step_name]}")
        return

    # Ra TOA does not depend on the year: run it once per scenario, without years
    year_chunks = [(None, None)] if step_name == "ratoa" else YEAR_CHUNKS

    # Check that scenario names are unique (log files are named after them)
    names = [s['name'] for s in SCENARIOS]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        print(f"[ERROR] Duplicate scenario names: {duplicates}")
        print("        Give each scenario a unique 'name' and run again.")
        return

    print("")

    # Track results
    all_results = []
    start_time = datetime.now()

    # Outer loop: scenarios
    for j, scenario in enumerate(SCENARIOS, 1):
        print(f"\n{'*'*80}")
        print(f"STARTING SCENARIO {j}/{len(SCENARIOS)}: {scenario['name']}")
        print(f"{'*'*80}\n")

        scenario_results = []  # Track results for THIS scenario only
        scenario_start_time = datetime.now()
        stop_scenario = False

        # Inner loop: year chunks
        for i, (start_year, end_year) in enumerate(year_chunks, 1):
            chunk_start_time = datetime.now()

            print(f"\n{'#'*80}")
            print(f"CHUNK {i}/{len(year_chunks)}: Processing years {years_text(start_year, end_year)}")
            print(f"SCENARIO {j}/{len(SCENARIOS)}: {scenario['name']}")
            print(f"{'#'*80}\n")

            # Update config
            if not update_config(start_year, end_year, scenario):
                scenario_results.append({
                    'chunk': i,
                    'scenario': scenario['name'],
                    'start_year': start_year,
                    'end_year': end_year,
                    'success': False,
                    'error': 'Failed to update config'
                })
                continue  # Skip to next chunk

            # Run the script
            success = run_main_script(i, start_year, end_year, scenario, step_name)

            chunk_elapsed = datetime.now() - chunk_start_time

            # Store result with all details
            scenario_results.append({
                'chunk': i,
                'scenario': scenario['name'],
                'start_year': start_year,
                'end_year': end_year,
                'success': success,
                'elapsed': str(chunk_elapsed)
            })

            print(f"Chunk {i} elapsed time: {chunk_elapsed}")

            if not success:
                if ON_FAILURE == "continue":
                    print(f"[WARNING] {scenario['name']} {years_text(start_year, end_year)} failed. Continuing (ON_FAILURE='continue').")
                    continue
                elif ON_FAILURE == "stop":
                    print(f"[WARNING] {scenario['name']} {years_text(start_year, end_year)} failed. Stopping (ON_FAILURE='stop').")
                    stop_scenario = True
                    break
                else:  # "ask"
                    user_input = input(f"\n[WARNING] {scenario['name']} {years_text(start_year, end_year)} failed. Continue to next chunk? (y/n): ")
                    if user_input.lower() != 'y':
                        print("Stopping execution as requested.")
                        stop_scenario = True
                        break

        # Scenario finished (or stopped) - create its summary
        scenario_elapsed = datetime.now() - scenario_start_time
        status_text = "STOPPED" if stop_scenario else "COMPLETE"
        print(f"\n{'*'*80}")
        print(f"SCENARIO {j}/{len(SCENARIOS)} {status_text}: {scenario['name']}")
        print(f"Scenario elapsed time: {scenario_elapsed}")
        print(f"Successful chunks: {sum(1 for r in scenario_results if r['success'])}/{len(scenario_results)}")
        print(f"{'*'*80}\n")

        create_summary_report(scenario_results, scenario, step_name)

        # Add to global results
        all_results.extend(scenario_results)

        # Stop remaining scenarios if requested
        if stop_scenario:
            print("Stopping all scenarios as requested.")
            break  # Breaks outer loop

    # Final overall summary
    total_elapsed = datetime.now() - start_time

    print(f"\n{'='*80}")
    print(f"RUN FINISHED")
    print(f"{'='*80}")
    print(f"Total time: {total_elapsed}")
    print(f"Total runs: {len(all_results)}")
    print(f"Successful: {sum(1 for r in all_results if r['success'])}/{len(all_results)}")
    print(f"\nScenario breakdown:")
    for scenario in SCENARIOS:
        scenario_runs = [r for r in all_results if r['scenario'] == scenario['name']]
        success_count = sum(1 for r in scenario_runs if r['success'])
        print(f"  {scenario['name']:40s}: {success_count}/{len(scenario_runs)}")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[WARNING] Execution interrupted by user (Ctrl+C)")
    except Exception as e:
        print(f"\n\n[ERROR] Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()