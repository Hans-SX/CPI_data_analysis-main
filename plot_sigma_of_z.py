#%%
import csv
import numpy as np
import argparse
import os
from os.path import join
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib import cm, colors as mcolors

from utils import kernel_smooth

"""
PART 2 of 2 -- fast step, re-run as often as you like.

Loads the Gaussian-fit results saved by fit_sigma_of_z.py (<refName>/<sigmaName>/width_analysis.npz),
applies the quality filter, makes the figures and fits sig_0.
Run fit_sigma_of_z.py first (once per data set, or again if --mag or the refocused images change).

Filtering is decided in PIXEL units; plotted values are in mm.
"""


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
parser.add_argument('--framesPerPoint', type=int, default=50,
                    help='Threshold of saturated frames acquired per data point (for the saturation percentage).')
args = parser.parse_args()

refpath = join(os.getcwd(), os.pardir, args.DataSet, args.refName)
outpath = join(refpath, args.sigmaName)

# ---- load the results of part 1 ----
results_file = join(outpath, "width_analysis.npz")
if not os.path.exists(results_file):
    raise FileNotFoundError(f"{results_file} not found: run fit_sigma_of_z.py for this data set first.")
d = np.load(results_file)
sigmas_2D = d['sigmas_2D']
coord     = d['coord']
err_cx    = d['err_cx']
err_cy    = d['err_cy']
err_sig   = d['err_sig']
avg_z     = d['avg_z']
pix_mm    = float(d['pix_mm'])
sigma_px  = d['sigma_px']
err_px    = d['err_px']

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
ax_width.errorbar(avg_z_rmsat[:rm_sat_zf], abs(sigmas_rmsat[:rm_sat_zf]), yerr=err_rmsat[:rm_sat_zf], fmt='s', markersize=2, capsize=2, label=r'Fitted width of refocused image, $\tilde\sigma$')
z_range = np.linspace(-2, 2, 21)
ax_width.plot(z_range, width_of_z(z_range, popt), label=rf'Fitted curve, $\tilde\sigma_0 = {popt[0]:.5f} \pm {sig0_err[0]:.5f}\ \mathrm{{mm}}$')
# ax_width.plot(avg_z_th[:z_filter], width_of_z(avg_z_th[:z_filter], popt), label='Fitted curve')
ax_width.set_xlabel('Axial position (mm)')
ax_width.set_ylabel('Sigma of Gaussian fit (mm)')
ax_width.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
ax_width.set_title('Object Size Inference')
add_saturation(fig_width, ax_width, avg_z_th[:z_filter], sat[:z_filter])
ax_width.legend(loc='upper right')
plt.savefig(join(outpath, "fitting_ref_width.png"), dpi='figure', transparent=False)
plt.close("all")
