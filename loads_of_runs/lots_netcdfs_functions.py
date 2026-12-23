# pull together all the functions that make processing lots of model runs easier
import xarray as xr
from glob import glob
import pandas as pd
import numpy as np
import os

# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
def root_attrs(f):
    """return the root attributes of a netcdf file"""
    with xr.open_dataset(f, engine="netcdf4", decode_times=False) as d:
        return dict(d.attrs)

# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
def open_all(files, group=None, assign_time=True, unique_idx = True):
    """
    Open a list of netcdf files and combine into one xarray dataset
    
    Args: 
        files (list): List of netcdf files to open
        group (str, optional): The group to open within each file
        assign_time (bool, optional): Whether to assign time coordinates
        unique_idx (bool, optional): Whether to assign unique indices to particles

    Returns:
        xarray.Dataset: The combined dataset
    """

    kw = dict(engine="netcdf4", decode_times=False)
    if group is not None:
        kw["group"] = group
    ds = xr.open_mfdataset(
        files,
        combine="nested",
        concat_dim="run",
        parallel=False,      # parallel=True can crash with netcdf4 groups
        **kw,)

    ## need to know which namelist corresponds to each run -> assign as variable
    per_run = [root_attrs(f) for f in files]
    namelists = [a["namelist_file"] for a in per_run]
    pyfiles   = [a["pyfile_name"] for a in per_run]
    ds.coords["namelist_file"] = ("run", namelists)
    ds.coords["pyfile_name"]   = ("run", pyfiles)

    ds_dims = ds.dims
    if unique_idx and 'particle' in ds_dims:
        ds = ds.assign_coords(run=np.arange(ds.sizes["run"]),
                              particle=np.arange(ds.sizes["particle"]),)
        pid = (ds["run"] * ds.sizes["particle"] + ds["particle"]).rename("pid")   # 0 to 809
        ds = ds.assign_coords(pid=pid)
        
    if assign_time:
        base_file = xr.open_dataset(f"{files[0]}", decode_times=False) 
        t = np.asarray(base_file["time"].values) 
        ds = ds.assign_coords(time=t)
    
    return  ds

# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
## splinter needs seperate function - as number of groups differ between each run
def open_splinter(files, group=None):
    kw = dict(engine="netcdf4", decode_times=False)
    if group is not None:
        kw["group"] = group
        
    def add_index(d):
        # give the variable-length dimension an index so xarray can pad it
        if "splinter_particle" in d.dims and "splinter_particle" not in d.coords:
            d = d.assign_coords(splinter_particle=np.arange(d.sizes["splinter_particle"]))
        return d

    return xr.open_mfdataset(
        files,
        combine="nested",
        concat_dim="run",
        join="outer",         # pad shorter runs up to the longest
        preprocess=add_index,
        parallel=False,       # parallel=True can crash with netcdf4 groups
        **kw,
    )

# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~
def select_particles(ds, regime, alt_range, quiescent=0.5, w_var="envi_vertical_velocity", alt_var="altitude", min_max_size = (None, None)):
    """
    in model output - pull out particles which meet altitude thresholds (and optionally min / max size thresholds)
    Mask ds to a w regime and altitude window; everything else becomes NaN.
    !! we drop rest of the dataframe that doesn't meet conditions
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
def pulling_out_pid_and_full_run(select_df, full_df):
    """
    after pull out particles which meet conditions from 'select_particles'
    pull out specific object identifyier - and the full dataframe
    """
    selected_pids = np.unique(select_df.pid.values) # IDs of the selected particles
    full_sel = full_df.where(full_df.pid.isin(selected_pids), drop=True) # pull out these particles

    return selected_pids, full_sel

# ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~ ~~
def rows_of_pids(opened_csv, full_sel_df):
    """
    of the full df - which contains the full information about particles which meet conditions
    go back to opened original csv - that details about what were intial conditions
    and pull out the initial conditions of matching particles
    """
    selected_namelist_names = [os.path.basename(p) for p in full_sel_df["namelist_file"].values]
    selected_namelist_rows = opened_csv[opened_csv['namelist'].isin(selected_namelist_names)]
    return selected_namelist_rows
