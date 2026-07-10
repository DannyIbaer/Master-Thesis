
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import periodogram
from scipy.ndimage import gaussian_filter1d
from ssqueezepy import ssq_cwt
from scipy.stats import chi2
from statsmodels.tsa.ar_model import AutoReg