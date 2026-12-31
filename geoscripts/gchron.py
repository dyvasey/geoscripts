"""
Module for general geochronology
"""
import numpy as np
from matplotlib.patches import Ellipse

LAMBDA_U238, LAMBDA_U235 = 1.55125e-10, 9.8485e-10 # /yr
U_238235 = 137.818 # 238U/235U ratio

def wetherill(t_ma):
    """Generates 206Pb/238U vs. 207Pb/235U for given age (Wetherill concordia curve)."""
    t = np.asarray(t_ma) * 1e6 # yr
    return np.expm1(LAMBDA_U235 * t), np.expm1(LAMBDA_U238 * t) # 207/235, 206/238

def tera_wasserburg(t_ma):
    """ Generates 207Pb/206Pb vs. 238U/206Pb for given age (Tera Wasserburg concordia curve)."""
    x75, y68 = wetherill(t_ma)
    return 1 / y68, x75 / (y68 * U_238235)               # 238/206, 207/206

def add_ellipse(ax, x, y, sx, sy, rho, **kw):
    """sx, sy are 1-sigma absolute; draws the 2-sigma confidence ellipse."""
    cov = np.array([[sx**2, rho*sx*sy], [rho*sx*sy, sy**2]])
    vals, vecs = np.linalg.eigh(cov)
    w, h = 2 * 2 * np.sqrt(vals[::-1])
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse((x, y), w, h, angle=angle, **kw))

def plot_concordia(ax, curve, t_min, t_max, ticks):
    ax.plot(*curve(np.linspace(t_min, t_max, 500)), "k", lw=1)
    for t in ticks:
        x, y = curve(t)
        ax.plot(x, y, "ko", ms=3)