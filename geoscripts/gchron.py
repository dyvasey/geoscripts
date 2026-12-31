"""
Module for general geochronology
"""
import numpy as np
from matplotlib.patches import Ellipse

LAMBDA_U238, LAMBDA_U235 = 1.55125e-10, 9.8485e-10 # /yr
U_238235 = 137.818 # 238U/235U ratio

def wetherill(t_ma):
    """
    Calculate Wetherill concordia ratios for given age(s).

    Parameters:
        t_ma: Age or array of ages (Ma)

    Returns:
        r75: 207Pb/235U ratio(s) (x axis)
        r68: 206Pb/238U ratio(s) (y axis)
    """
    t = np.asarray(t_ma) * 1e6 # yr
    return np.expm1(LAMBDA_U235 * t), np.expm1(LAMBDA_U238 * t) # 207/235, 206/238

def tera_wasserburg(t_ma):
    """
    Calculate Tera-Wasserburg concordia ratios for given age(s).

    Parameters:
        t_ma: Age or array of ages (Ma). Must be > 0, as 238U/206Pb is
            infinite at 0 Ma.

    Returns:
        r86: 238U/206Pb ratio(s) (x axis)
        r76: 207Pb/206Pb ratio(s) (y axis)
    """
    x75, y68 = wetherill(t_ma)
    return 1 / y68, x75 / (y68 * U_238235)               # 238/206, 207/206

def add_ellipse(ax, x, y, sx, sy, rho, **kw):
    """
    Add 2 sigma error ellipse for a single analysis to axes.

    Note that a 2 sigma ellipse encloses ~86.5% of the probability in two
    dimensions, not 95%. Axes limits are not updated.

    Parameters:
        ax: Axes on which to plot
        x: x value (center of ellipse)
        y: y value (center of ellipse)
        sx: 2 sigma absolute error on x
        sy: 2 sigma absolute error on y
        rho: Error correlation between x and y (-1 to 1)
        **kw: Keyword arguments passed to matplotlib Ellipse

    Returns:
        None
    """
    cov = np.array([[sx**2, rho*sx*sy], [rho*sx*sy, sy**2]])
    vals, vecs = np.linalg.eigh(cov)
    w, h = 2 * np.sqrt(vals[::-1])
    angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse((x, y), w, h, angle=angle, **kw))

def plot_concordia(ax, curve, t_min, t_max, ticks):
    """
    Plot concordia curve with optional age markers.

    Parameters:
        ax: Axes on which to plot
        curve: Function returning x and y ratios for given ages in Ma
            (wetherill or tera_wasserburg)
        t_min: Minimum age of curve (Ma)
        t_max: Maximum age of curve (Ma)
        ticks: Iterable of ages (Ma) to mark with points on the curve

    Returns:
        None
    """
    ax.plot(*curve(np.linspace(t_min, t_max, 500)), "k", lw=1)
    for t in ticks:
        x, y = curve(t)
        ax.plot(x, y, "ko", ms=3)
