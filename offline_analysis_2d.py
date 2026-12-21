"""CPU-only measurements and descriptive statistics from saved outputs."""
import math
import numpy as np
from scipy.ndimage import sobel
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist


def boundary_gradient(image, band):
    """Mean Sobel magnitude in the saved GT boundary band; not a clinical blur score."""
    a=np.asarray(image,dtype=float)
    band=np.asarray(band,dtype=bool)
    if a.ndim!=3 or a.shape[-1]!=3 or a.shape[:2]!=band.shape:
        raise ValueError("Expected HWC RGB and matching boundary band")
    if not np.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise ValueError("Expected normalized image")
    if not band.any():
        return None
    gray=a @ np.array([.299,.587,.114])
    gx=sobel(gray,axis=1,mode="reflect")/8
    gy=sobel(gray,axis=0,mode="reflect")/8
    return float(np.hypot(gx,gy)[band].mean())


def low_gradient_ids(rows, fraction=1/3):
    if not 0<fraction<=1:
        raise ValueError("Invalid fraction")
    eligible=sorted((r for r in rows if r["boundary_gradient"] is not None),
                    key=lambda r:(r["boundary_gradient"],r["case_name"]))
    return {r["case_name"] for r in eligible[:math.ceil(len(eligible)*fraction)]}


def high_error_reliability(error,r,band):
    error,r,band=np.asarray(error),np.asarray(r),np.asarray(band,dtype=bool)
    if error.shape!=r.shape or error.shape!=band.shape:
        raise ValueError("Shape mismatch")
    if not np.isfinite(error).all() or not np.isfinite(r).all():
        raise ValueError("Nonfinite geometry values")
    if not band.any():
        return None
    e=error[band]
    # Keep tied values together. Top quintile means >= 80th percentile.
    return float(r[band][e>=np.quantile(e,.8)].mean())


def failure_groups(rows):
    """Descriptive candidate selection; no attribution of causal failure."""
    valid=[r for r in rows if r["boundary_sdf_mae"] is not None
           and r["high_error_r"] is not None]
    if not valid:
        return {}, {"error_median":None,"high_error_r_median":None,"low_dice_cutoff":None}
    em=float(np.median([r["boundary_sdf_mae"] for r in valid]))
    rm=float(np.median([r["high_error_r"] for r in valid]))
    dc=float(np.quantile([r["ours_dice"] for r in valid],1/3))
    groups={}
    for r in valid:
        if r["ours_dice"]<=dc and r["boundary_sdf_mae"]>em:
            groups[r["case_name"]]="high_error_high_r" if r["high_error_r"]>=rm else "high_error_low_r"
    return groups, {"error_median":em,"high_error_r_median":rm,"low_dice_cutoff":dc}


def extent(mask):
    """Foreground area and maximum distance between foreground pixel centers.

    Use convex hull vertices, with a collinear fallback. Empty and single
    foreground pixel have zero diameter. No physical spacing is assumed.
    """
    a=np.asarray(mask)
    if a.ndim!=2 or not np.isin(a,(0,1)).all():
        raise ValueError("Expected binary 2D mask")
    pts=np.argwhere(a!=0)
    n=len(pts)
    if n<=1:
        return n,0.
    centered=pts-pts[0]
    if np.linalg.matrix_rank(centered)<2:
        # Along a line, extreme values on any nonconstant axis give endpoints.
        axis=int(np.argmax(np.ptp(pts,axis=0)))
        return n,float(np.linalg.norm(pts[pts[:,axis].argmax()]-pts[pts[:,axis].argmin()]))
    hull=ConvexHull(pts)
    return n,float(pdist(pts[hull.vertices]).max())


def measurement(pred,gt):
    pa,pd=extent(pred)
    ga,gd=extent(gt)
    return {"pred_area_px2":pa,"gt_area_px2":ga,
            "pred_diameter_px":pd,"gt_diameter_px":gd,
            "area_abs_error_px2":abs(pa-ga),"diameter_abs_error_px":abs(pd-gd),
            "area_relative_error_pct":100*abs(pa-ga)/ga if ga else None,
            "diameter_relative_error_pct":100*abs(pd-gd)/gd if gd else None,
            "empty_prediction":pa==0}


def describe(values):
    x=np.asarray([v for v in values if v is not None],dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite statistic")
    return {"n":int(x.size),"mean":float(x.mean()) if x.size else None,
            "std":float(x.std(ddof=1)) if x.size>1 else None,
            "median":float(np.median(x)) if x.size else None}
