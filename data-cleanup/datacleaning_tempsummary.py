import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# --- 1. Distinct Input and Output Paths ---
SOIL_DIR = Path("Soil Data")
MET_DIR = Path("Met Data")

OUTPUT_SOIL_DIR = Path("cleaned_soil_data")
OUTPUT_MET_DIR = Path("cleaned_met_data")
SUMMARY_DIR = Path("summary_reports")

def get_unique_station_ids(soil_dir, met_dir):
    """Scans the directories and returns a sorted list of all unique station IDs."""
    stations = set()
    if soil_dir.exists():
        for f in soil_dir.glob("*.dat"):
            stations.add(f.stem)
    if met_dir.exists():
        for f in met_dir.glob("*_met.dat"):
            stations.add(f.name.replace("_met.dat", ""))
    return sorted(list(stations))

def load_soil_data(station_id, base_dir):
    """Loads TxSON soil data, skipping the 5-line metadata header."""
    file_path = base_dir / f"{station_id}.dat"
    if not file_path.exists():
        return None
        
    df = pd.read_csv(file_path, sep=",", skiprows=5, on_bad_lines='warn', low_memory=False)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']) 
    df = df.set_index('Date')
    df.columns = df.columns.str.strip()
    
    for col in ['SWC_5', 'SWC_10', 'SWC_20', 'SWC_50', 'T_5', 'T_10', 'T_20', 'T_50', 'Ppt', 'Flag']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def load_met_data(station_id, base_dir):
    """Loads Campbell Sci meteorological data, skipping headers and renaming columns."""
    file_path = base_dir / f"{station_id}_met.dat"
    if not file_path.exists():
        return None
        
    df = pd.read_csv(file_path, sep=",", skiprows=[0, 1, 2, 3, 4, 5, 7, 8], on_bad_lines='warn', low_memory=False)
    df.columns = df.columns.str.strip()
    
    rename_dict = {
        'TIMESTAMP': 'Date',
        'Rain_mm_Tot': 'Ppt',
        'AirTC_Avg': 'Tair',
        'WS_ms_S_WVT': 'Wind speed',
        'WindDir_D1_WVT': 'Wind direction',
        'SlrW_Avg': 'Srad'
    }
    df = df.rename(columns=rename_dict)
    
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Date']) 
    df = df.set_index('Date')
    
    for col in ['Ppt', 'Tair', 'RH', 'Wind speed', 'Wind direction', 'Srad']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    return df

def record_out_of_range_blocks(df, station_id, dataset_type):
    """Identifies consecutive blocks of out-of-range temperature data and records their ranges."""
    blocks_summary = []
    
    # We only care about temperature variables for this summary
    target_cols = ['T_5', 'T_10', 'T_20', 'T_50'] if dataset_type == 'soil' else ['Tair']
    
    for col in target_cols:
        if col in df.columns:
            # 1. Create a boolean mask of out-of-range values BEFORE they are turned to NaN
            out_mask = (df[col] < -30) | (df[col] > 60)
            
            if not out_mask.any():
                continue # Skip if this sensor never failed
                
            # 2. Identify consecutive blocks of True values
            # This creates a unique ID for each continuous chunk of out-of-range errors
            block_ids = (out_mask != out_mask.shift()).cumsum()
            
            # Filter the dataframe to only the bad rows and append their block ID
            bad_data = df[out_mask].copy()
            bad_data['block_id'] = block_ids[out_mask]
            
            # 3. Group by the block ID to find the start and end of each gap
            for _, group in bad_data.groupby('block_id'):
                start_time = group.index.min().strftime('%Y-%m-%d %H:%M:%S')
                end_time = group.index.max().strftime('%Y-%m-%d %H:%M:%S')
                hours_affected = len(group)
                
                blocks_summary.append({
                    'Station': station_id,
                    'Dataset': dataset_type.upper(),
                    'Feature': col,
                    'Gap_Start': start_time,
                    'Gap_End': end_time,
                    'Hours_Affected': hours_affected
                })
                
    return blocks_summary

def find_and_replace_wrong_data(dfc):
    """Replaces values outside valid physical bounds with NaN."""
    for col in ['SWC_5', 'SWC_10', 'SWC_20', 'SWC_50']:
        if col in dfc.columns: dfc.loc[(dfc[col] < 0) | (dfc[col] > 0.6), col] = np.nan
    if 'Ppt' in dfc.columns: dfc.loc[dfc['Ppt'] < 0, 'Ppt'] = np.nan
    if 'RH' in dfc.columns: dfc.loc[(dfc['RH'] < 0) | (dfc['RH'] > 100), 'RH'] = np.nan
    if 'Wind speed' in dfc.columns: dfc.loc[(dfc['Wind speed'] < 0) | (dfc['Wind speed'] > 25), 'Wind speed'] = np.nan
    if 'Wind direction' in dfc.columns: dfc.loc[(dfc['Wind direction'] < 0) | (dfc['Wind direction'] > 360), 'Wind direction'] = np.nan
    if 'Srad' in dfc.columns: dfc.loc[dfc['Srad'] < 0, 'Srad'] = np.nan
    for col in ['T_5', 'T_10', 'T_20', 'T_50', 'Tair']:
        if col in dfc.columns: dfc.loc[(dfc[col] < -30) | (dfc[col] > 60), col] = np.nan
    return dfc

def process_and_save(df, station_id, dataset_type, output_dir, master_block_list):
    """Handles the timeline fixing, logging gaps, cleaning, and exporting."""
    if df is None or df.empty:
        return
        
    out_path = output_dir / f"{station_id}_{dataset_type}_cleaned.csv"
    if out_path.exists():
        print(f"  -> Skipping {dataset_type.upper()} for {station_id}, already processed.")
        return

    # 1. Drop duplicates
    df = df[~df.index.duplicated(keep='first')]
    
    # 2. Force continuous hourly timeline
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq='H')
    continuous_df = df.reindex(full_idx)
    
    # 3. Analyze and record the out-of-range blocks BEFORE replacing them
    blocks = record_out_of_range_blocks(continuous_df, station_id, dataset_type)
    master_block_list.extend(blocks)
    
    # 4. Clean bad data (Replace out-of-bounds with NaNs)
    final_df = find_and_replace_wrong_data(continuous_df)
    
    # 5. Save to CSV
    os.makedirs(output_dir, exist_ok=True)
    final_df.to_csv(out_path, na_rep="NaN", index_label='Date')
    print(f"  -> Saved {len(final_df)} records to {out_path.name}")

def process_station(station_id, master_block_list):
    """Process a single station, routing soil and met data independently."""
    print(f"\nProcessing Station: {station_id}...")
    
    # Process Soil independently
    df_soil = load_soil_data(station_id, SOIL_DIR)
    process_and_save(df_soil, station_id, 'soil', OUTPUT_SOIL_DIR, master_block_list)
    
    # Process Met independently
    df_met = load_met_data(station_id, MET_DIR)
    process_and_save(df_met, station_id, 'met', OUTPUT_MET_DIR, master_block_list)

def main():
    # Verify input directories exist
    if not SOIL_DIR.exists() and not MET_DIR.exists():
        print(f"Error: Could not find '{SOIL_DIR}' or '{MET_DIR}' in the current directory.")
        return

    station_ids = get_unique_station_ids(SOIL_DIR, MET_DIR)
    print(f"Found {len(station_ids)} unique stations to process.\n")
    
    # List to collect all the gap reports
    master_block_list = []
    
    # Process all available stations
    for station_id in station_ids:
        process_station(station_id, master_block_list)
        
    # Export the Block Summary Report
    if master_block_list:
        os.makedirs(SUMMARY_DIR, exist_ok=True)
        summary_df = pd.DataFrame(master_block_list)
        summary_path = SUMMARY_DIR / "Temp_Out_Of_Range_Blocks_Summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\n✅ Temperature Gap Report saved to: {summary_path}")
    else:
        print("\n✅ All stations processed. (No out-of-range temperature data was found!)")

if __name__ == "__main__":
    main()