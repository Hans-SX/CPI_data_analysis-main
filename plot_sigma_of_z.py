#%%
import csv
import numpy as np
import argparse
import os
from os.path import join
from joblib import Parallel, delayed
from re import search
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib import cm, colors as mcolors

from utils import Timer, fit_gaussian_2D, kernel_smooth

"""
Fitting the refocused image to a 2D Gaussian, find the width of it and the center shifting in x and y when moving along z.
Inputs are the positions z and the corresponding refocused image file.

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

def width_of_z(z, sig_0):
    return np.sqrt(sig_0**2 / 2 + z**2 * (532 * 1e-6)**2 / (2 * 2**2 * np.pi**2 * sig_0**2))
#%%
parser = argparse.ArgumentParser()
parser.add_argument('--DataSet', type=str)
parser.add_argument('--refName', nargs='?', default='refocused', type=str)
parser.add_argument('--sigmaName', nargs='?', default='sigma_of_z', type=str)
parser.add_argument('--maxErrPix', type=float, default=1.0,
                    help='Keep points whose std error on sigma is below this many pixels.')
parser.add_argument('--maxSigmaPix', type=float, default=None,
                    help='Optional: also drop points whose |sigma| exceeds this many pixels (Oct6 used 6).')
parser.add_argument('--mag', type=float, default=4.2,
                    help='Magnification between object plane and the refocused-image grid. '
                         '1 = report sizes on the sensor; set the spatial-arm magnification to report object-plane mm.')
parser.add_argument('--framesPerPoint', type=int, default=50,
                    help='Threshold of saturated frames acquired per data point (for the saturation percentage).')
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

pos_platf = []
time_platf = []
with open(join(os.getcwd(), os.pardir, args.DataSet, 'positions.csv'), 'r', newline='', encoding='utf-8') as file:
    reader = csv.reader(file)
    next(reader)  # Skip header row
    for row in reader:
        pos_platf.append(float(row[1]))
        time_platf.append(float(row[0]))
pos_platf = np.array(pos_platf, dtype=float) - 8.8 # 8.8 is the position of the focal plane on the platform measure.
time_platf = np.array(time_platf, dtype=float)

# ---- quality filter, decided in pixels so it does not depend on binning / pixel size ----
keep = np.isfinite(sigma_px) & np.isfinite(err_px[:, 2]) & (err_px[:, 2] < args.maxErrPix)
if args.maxSigmaPix is not None:
    keep &= np.abs(sigma_px) < args.maxSigmaPix
threshold = np.where(keep)
print(f"pixel size used: {pix_mm:.6g} mm | kept {keep.sum()} / {keep.size} points")

sigmas = sigmas_2D[threshold]
avg_z_th = avg_z[threshold]
coord_th = coord[threshold]
err_cx = err_cx[threshold]
err_cy = err_cy[threshold]
err_sig = err_sig[threshold] 

# Saturated frames.
sat = np.load(join(os.getcwd(), os.pardir, args.DataSet, "saturated_analysis", "n_saturated_frames.npz"), allow_pickle=True)

sat = sat['n_saturated_frames']             # The array recorded the num of saturated frames for each data point.
sat = sat[threshold]
frames = np.where(sat != 0)[0]              # Only data points with at least 1 saturated frame.
sat_z = avg_z_th[frames]
weights = sat[frames] * 100 / args.framesPerPoint
has_sat = weights.size > 0

if has_sat:
    norm = mcolors.Normalize(vmin=weights.min(), vmax=weights.max())        # Normalizing the weights.
    cmap = plt.get_cmap('Reds')
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'reds_trim', cmap(np.linspace(0.15, 0.7, 256)))
    strip_colors = cmap(norm(weights))


def add_saturation(fig, ax, x_all, sat_all):
    """Shade each saturated point with a strip sized in x data units.

    x_all, sat_all: x position and saturated-frame count of EVERY point shown on the plot
    (saturated or not). Each point owns the interval from halfway to its left neighbour to
    halfway to its right neighbour (in sorted x). Saturated points fill their interval with
    colour; unsaturated points (sat == 0) leave theirs white, at any zoom.
    """
    if not has_sat:
        return
    x_all = np.asarray(x_all, dtype=float)
    sat_all = np.asarray(sat_all, dtype=float)
    if x_all.shape != sat_all.shape:
        raise ValueError(f"add_saturation: {x_all.size} positions but {sat_all.size} saturation counts")
    ok = np.isfinite(x_all)
    x, s = x_all[ok], sat_all[ok]
    if x.size == 0:
        return
    order = np.argsort(x, kind='stable')
    x, s = x[order], s[order]

    if x.size == 1:
        edges = np.array([x[0] - 0.5, x[0] + 0.5])
    else:
        mid = (x[1:] + x[:-1]) / 2
        edges = np.concatenate(([2 * x[0] - mid[0]], mid, [2 * x[-1] - mid[-1]]))  # outer points: mirror the half-gap

    span_colors = cmap(norm(s * 100 / args.framesPerPoint))
    for left, right, c, n_sat in zip(edges[:-1], edges[1:], span_colors, s):
        if n_sat > 0:
            ax.axvspan(left, right, color=c, linewidth=0, zorder=0)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label='Saturated frames in proportion (%)')


fig_width, ax_width = plt.subplots()
ax_width.errorbar(avg_z_th, abs(sigmas), yerr=err_sig, fmt='s', markersize=2, capsize=2, label='Sigma')
ax_width.set_xlabel('Axial position (mm)')
ax_width.set_ylabel('Sigma of Gaussian fit (mm)')
ax_width.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
ax_width.set_title('Estimated width.')
add_saturation(fig_width, ax_width, avg_z_th, sat)
ax_width.legend(loc='lower right')
plt.savefig(join(outpath, "estimated_width.png"), dpi='figure', transparent=False)
plt.close("all")


for k, name in enumerate(['x', 'y']):
    c = coord_th[:, k]
    e = err_cx if k == 0 else err_cy
    t = np.arange(len(c))
    tg, m, s, w = kernel_smooth(t, c, bw=4.0)

    fig, ax1 = plt.subplots()
    ax1.set_xlabel('Data point index (time order)')
    ax1.set_ylabel('Center coordinates of Gaussian fit (mm)')
    ax1.errorbar(t, c, yerr=e, fmt='s', markersize=2, capsize=2, label=f'Center {name}')
    ax1.plot(tg, m, color="k", lw=2, label="Smoothed mean", zorder=5)
    ax1.fill_between(tg, m - s, m + s, color="k", alpha=0.2,
                     label="±1σ fluctuation", zorder=4)
    ax1.grid(True, alpha=0.3)
    ax1.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax1.legend(loc='lower right')
    add_saturation(fig, ax1, t, sat)
    plt.savefig(join(outpath, f"Center_{name}_of_sigma.png"), dpi='figure', transparent=False)
    plt.close("all")


# Filter out aberration points and highly saturated data points separately.
z_filter = 71 #70       # The 72nd is at 1.977mm, remove 2 for there are 2 outliers. 71 will make the function and points look better in figure.
rm_sat_zf = 43 #43    # There are 26+2 data points 100% saturated.

rm_sat = np.where(sat < args.framesPerPoint)[0]
# rm_sat = np.where(sat < 40)[0]
sigmas_rmsat = sigmas[rm_sat]
err_rmsat = err_sig[rm_sat]
avg_z_rmsat = avg_z_th[rm_sat]

# popt, pcov = curve_fit(width_of_z, avg_z_rmsat[:rm_sat_zf], sigmas_rmsat[:rm_sat_zf])
popt, pcov = curve_fit(width_of_z, avg_z_rmsat[:rm_sat_zf], sigmas_rmsat[:rm_sat_zf], sigma=err_rmsat[:rm_sat_zf])
sig0_err = np.sqrt(np.diag(pcov))

np.savez(join(outpath, "fitted_sig0"), sig0=popt[0], err=sig0_err[0])
print(f"Estimated object size (sig_0): {popt[0]} +- {sig0_err[0]} mm.")

fig_width, ax_width = plt.subplots()
ax_width.errorbar(avg_z_rmsat[:rm_sat_zf], abs(sigmas_rmsat[:rm_sat_zf]), yerr=err_rmsat[:rm_sat_zf], fmt='s', markersize=2, capsize=2, label='Sigma')
z_range = np.linspace(-2, 2, 21)
ax_width.plot(z_range, width_of_z(z_range, popt), label=rf'Fitted curve, $\tilde\sigma_0 = {popt[0]:.5f} \pm {sig0_err[0]:.5f}\ \mathrm{{mm}}$')
# ax_width.plot(avg_z_th[:z_filter], width_of_z(avg_z_th[:z_filter], popt), label='Fitted curve')
ax_width.set_xlabel('Axial position (mm)')
ax_width.set_ylabel('Sigma of Gaussian fit (mm)')
ax_width.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
ax_width.set_title('Fitting of Estimated Width.')
add_saturation(fig_width, ax_width, avg_z_th[:z_filter], sat[:z_filter])
ax_width.legend(loc='upper right')
plt.savefig(join(outpath, "fitting_estimated_width.png"), dpi='figure', transparent=False)
plt.close("all")
