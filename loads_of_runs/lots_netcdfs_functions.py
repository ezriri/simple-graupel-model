# pull together all the functions that make processing lots of model runs easier
import xarray as xr
from glob import glob
import pandas as pd
import numpy as np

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
