#%%
import numpy as np
import argparse
import os
from os.path import join
from joblib import Parallel, delayed
from re import search

from utils import Timer, fit_gaussian_2D

"""
PART 1 of 2 -- slow step, run once per data set.

Fitting the refocused image to a 2D Gaussian, find the width of it and the center shifting in x and y when moving along z.
Inputs are the positions z and the corresponding refocused image file.
Results are saved to <refName>/<sigmaName>/width_analysis.npz; plot_sigma_of_z.py loads them and makes the figures.

All fitting and filtering is done in PIXEL units; the conversion to mm happens once, at the end.
  lengths (sigma, x0, y0, their std errors)  ->  * pix_mm
  variances / covariances of lengths         ->  * pix_mm**2
"""


def find_sigmas(imgpath):
    refVec = np.load(imgpath, allow_pickle=True)
    refVec = np.array(refVec, dtype=float)
    try:
        fit = fit_gaussian_2D(refVec, ls=False)
    except RuntimeError:                       # curve_fit did not converge: keep the point as NaN instead of crashing
        nan3 = np.full(3, np.nan)
        return np.nan, nan3, np.full(2, np.nan), np.full(2, np.nan), np.full((5, 5), np.nan)
    sigma = fit[3]
    var_xy_sigma = np.asarray(fit[5], dtype=float)   # variances of x0, y0, sigma (pixel**2)
    center = np.array(fit[1:3], dtype=float)
    center_guess = fit[6]
    pcov = np.asarray(fit[7], dtype=float)
    return sigma, var_xy_sigma, center, center_guess, pcov

#%%
parser = argparse.ArgumentParser()
parser.add_argument('--DataSet', type=str)
parser.add_argument('--refName', nargs='?', default='refocused', type=str)
parser.add_argument('--sigmaName', nargs='?', default='sigma_of_z', type=str)
parser.add_argument('--mag', type=float, default=4.2,
                    help='Magnification between object plane and the refocused-image grid. '
                         '1 = report sizes on the sensor; set the spatial-arm magnification to report object-plane mm.')
args = parser.parse_args()

datapath = join(os.getcwd(), os.pardir, args.DataSet, 'data')
refpath = join(os.getcwd(), os.pardir, args.DataSet, args.refName)
outpath = join(refpath, args.sigmaName)

config_file = os.path.join(refpath, "config.py")
config = {}
with open(config_file) as f:
    exec(f.read(), config)

pix_mm = config['binA'] * config['dpA'] / args.mag     # size of one refocused-image pixel in mm


z_from_slope = np.load(join(refpath, 'z_from_slope.npz'))
refVecpath = join(refpath, 'refVecs')
reflist = [f for f in os.listdir(refVecpath) if f.endswith('_refVec.npy')]
reflist.sort(key=lambda f: int(search(r'(\d+)', f).group(1)))
reflist = [join(refpath, 'refVecs', f) for f in reflist]

if not os.path.exists(outpath):
    os.makedirs(outpath)
avg_z = z_from_slope['avg_z']
z_from_x = z_from_slope['z_from_x']
z_from_y = z_from_slope['z_from_y']

timer = Timer()
timer.start("Sigma analysis of refocused images")

res = Parallel(n_jobs=-1, backend="loky")(delayed(find_sigmas)
                            (imgpath) for imgpath in reflist)

timer.stop("Sigma analysis of refocused images")

# ---- results in pixel units ----
sigma_px = np.array([r[0] for r in res], dtype=float)
var_px2  = np.array([r[1] for r in res], dtype=float)      # (N, 3): var x0, var y0, var sigma
coord_px = np.array([r[2] for r in res], dtype=float)      # (N, 2): x0, y0
pcov_px  = np.array([r[4] for r in res], dtype=float)      # (N, 5, 5), mixed units (A, x0, y0, sigma, offset)
err_px   = np.sqrt(var_px2)                                # std errors, pixels

# ---- conversion to mm (lengths scale by pix_mm, variances by pix_mm**2) ----
sigmas_2D = sigma_px * pix_mm
coord     = coord_px * pix_mm
err       = err_px * pix_mm
err_cx, err_cy, err_sig = err[:, 0], err[:, 1], err[:, 2]

np.save(join(outpath, "pcov_analysis_px"), pcov_px)        # kept in pixels: A and offset are not lengths
np.savez(join(outpath, "width_analysis"), sigmas_2D=sigmas_2D, err_cx=err_cx, err_cy=err_cy,
         err_sig=err_sig, coord=coord, avg_z=avg_z, pix_mm=pix_mm,
         sigma_px=sigma_px, err_px=err_px, coord_px=coord_px)
print(f"Saved fit results for {sigma_px.size} points to {join(outpath, 'width_analysis.npz')}")
