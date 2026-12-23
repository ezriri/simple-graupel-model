# py script to make a set of namelists (+ csv which holds the values of all namelists)
# !! need to provide a csv with the variables to be changed / are fixed
## csv must contain the columns "fixed", "min", "middle", "max"
# !! need a base namelist to start with

import sys
import math
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from netCDF4 import Dataset # !! new - building netcdf
import os # file saving 
import xarray as xr
from pathlib import Path
import importlib.util
from glob import glob
import seaborn as sns
import imageio
import tempfile
import pandas as pd
from metpy.calc import wind_direction, wind_speed
from metpy.units import units
from tracemalloc import start
import argparse, csv, itertools, re, subprocess
from pathlib import Path

sys.path.append('/home/users/esree/dcmex_instruments/faam_data/')
# loads of homemade functions <3 <3
from faam_data_functions import faam_mo_files, time_adjust, get_nc_variable, mask_data, flatten_20hz_variable, mo_mean, datetime_to_sec, cloud_pass_time
from faam_data_functions_v2 import faam_mo_files_v2, make_cdp_psd_v2, make_cdp_conc

output_loc = Path('/home/users/esree/simple-graupel-model/loads_of_runs/namelists/')
os.makedirs(output_loc, exist_ok=True)

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
test_csv = '/home/users/esree/simple-graupel-model/loads_of_runs/numbers_to_change_test.csv' # csv file which contains all the values of variables
base_namelist = '/home/users/esree/simple-graupel-model/namelist_v4_1_template.txt' # base namelist, to fill in
csv_name = 'iteration_1' # name of csv which contains information of all the namelists
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

def set_var(lines, name, value, required=True):
    """
    Set `name = value`, even if the template line is blank ('maxup = ').
    Keeps any trailing # comment.
    """
    pat = re.compile(rf"^\s*{re.escape(name)}\s*=\s*([^#]*?)\s*(#.*)?$")
    out, hit = [], False
    for ln in lines:
        m = pat.match(ln)
        if m and not hit:
            comment = f"   {m.group(2)}" if m.group(2) else ""
            ln, hit = f"{name} = {value}{comment}", True
        out.append(ln)
    if not hit:
        if required:
            raise KeyError(f"'{name}' not found in template")
        print(f"WARNING: '{name}' not in template, skipped")
    return out


varied = {}   # name -> list of value strings (kept as written, e.g. '1.60E+08')
fixed = {}    # name -> value string (only used to override the template if you want)
with open(test_csv, newline="") as f:          # newline="" copes with the \r line endings
    for row in csv.DictReader(f):
        #print(row)
        name = row["variable"].strip()
        vals = [row[k].strip() for k in ("min", "middle", "max")] # variables that we will change
        fixed_val = row["fixed"].strip() # variables kept the same
        if fixed_val:
            fixed[name] = fixed_val
        if all(vals):
            varied[name] = vals
        # fixed rows are already in the template, so nothing to do

names = list(varied)
combos = list(itertools.product(*varied.values()))
template = Path(base_namelist).read_text().splitlines()

# code to produce a load of namelists - and make csv file containing all the values

paths = []
fixed_names = list(fixed)

with open(output_loc / f"{csv_name}.csv", "w", newline="") as mf:
    w = csv.writer(mf)
    w.writerow(["index", "namelist"] + names + fixed_names)
    #for i in range(5):
    for i, combo in enumerate(combos):
        combo = combos[i]
        lines = template
        for n, v in fixed.items():
            lines = set_var(lines, n, v, required=False)
        for n, v in zip(names, combo):
            lines = set_var(lines, n, v)
        blanks = [l.split("=")[0].strip() for l in lines
                  if re.match(r"^\s*\w+\s*=\s*(#.*)?$", l)]
        if blanks and i == 0:
            print(f"WARNING: these variables are still blank in the namelists: {blanks}")
        p = output_loc / f"namelist_{i:05d}.txt"
        p.write_text("\n".join(lines) + "\n")
        paths.append(p)
        w.writerow([i, p.name] + list(combo) + [fixed[n] for n in fixed_names])

# make a namlist of namelists - to loop through in sbatch script
Path(output_loc, "namelist_list.txt").write_text("\n".join(map(str, paths)) + "\n")