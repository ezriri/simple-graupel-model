# sister function list to lots_netcdfs_functions.py - but for observations
from glob import glob
import pandas as pd
import numpy as np


def csv_names_function(csv_loc):
    all_csvs = sorted(glob(f'{csv_loc}*pass_data.csv'))
    names_of_csvs = [f.split('/')[-1] for f in all_csvs]
    return names_of_csvs
# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~>~

def open_graupel_summary_csvs(csv_loc, csv_name):
    summary_csv = sorted(glob(f'{csv_loc}*all_passes_stats.csv'))
    thermal_csv = sorted(glob(f'{csv_loc}*thermal_split_stats.csv'))
    summary_df = pd.read_csv(summary_csv[0])
    thermal_df = pd.read_csv(thermal_csv[0])
    a_csv = pd.read_csv(csv_loc + csv_name)
    csv_time = csv_name.split('/')[-1][:13]

    time_str = csv_time.split('_')#[0:1]
    matching_time_str = f'{time_str[0]}_{time_str[1]}'

    thermal_rows = thermal_df[thermal_df['pass'].str.contains(matching_time_str, regex=False, na=False)]
    summary_rows = summary_df[summary_df['pass'].str.contains(matching_time_str, regex=False, na=False)]

    # filter out where valid graupel measurements
    graupel_mask = (~a_csv['CP_N_ch0_um_max_bin_mid'].isna()) | (~a_csv['CP_N_ch1_um_max_bin_mid'].isna()) | (~a_csv['CP_N_hvps_um_max_bin_mid'].isna())
    graupel_csv = a_csv[graupel_mask]
    graupel_csv = graupel_csv.rename(columns={'Unnamed: 0': 'second'})
    
    return { "graupel": graupel_csv, "thermal": thermal_rows, "summary": summary_rows}


# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
def split_by_regime(df, w_col="faam_w_m s-1", quiescent=0.5):
    """Split observations into updraft / quiescent / downdraft."""
    w = df[w_col]
    return {
        "up":        df[w >  quiescent],
        "quiescent": df[w.abs() <= quiescent],
        "down":      df[w < -quiescent],}

# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
def select_particles(ds, regime, alt_range, quiescent=0.5, w_var="envi_vertical_velocity", alt_var="altitude", min_max_size = (None, None)):
    """
    Mask ds to a w regime and altitude window; everything else becomes NaN.
    """
    w = ds[w_var]
    if regime == "up":
        w_mask = w > quiescent
    elif regime == "down":
        w_mask = w < -quiescent
    elif regime == "quiescent":
        w_mask = abs(w) <= quiescent
    else:
        raise ValueError(f"unknown regime {regime!r}")

    lo, hi = alt_range
    alt_mask = (ds[alt_var] >= lo) & (ds[alt_var] <= hi)

    if min_max_size != (None, None):
        min_size, max_size = min_max_size
        size_mask = (ds["diameter"] >= min_size) & (ds["diameter"] <= max_size)
        mask = (w_mask & alt_mask & size_mask).compute()
    else:
        mask = (w_mask & alt_mask).compute()
    return ds.where(mask, drop=True), int(mask.sum())

# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
def min_mean_max_p(data, columns):
    """Calculate the minimum, mean, and maximum of a set of columns in a DataFrame."""
    p_sizes = data[columns].max(axis=1).values / 1000
    p_mean = np.nanmean(p_sizes)
    p_max = np.nanmax(p_sizes)
    p_min = np.nanmin(p_sizes)
    return p_mean, p_max, p_min

# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
def ch0_ch1_mean(data, columns):
    subset = data[columns].dropna(how="all")
    subset_mean = subset.mean(axis=1)
    return subset_mean

