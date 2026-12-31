"""M-pirical: empirical mass, radius, mean density and surface gravity of M dwarfs from parallax and Ks.

    import mpirical
    r = mpirical.estimate(parallax=100.0, parallax_err=0.05, ks=6.50, ks_err=0.02)
    print(r)
    r.mass.median, r.radius.lo68, r.density_cgs.hi68, r.samples["mass"]

Stars outside the calibrated range are refused with mpirical.OutOfRangeError; see mpirical.LIMITS.
"""
from .core import (LIMITS, MAX_KS_ERR, MAX_OUTSIDE, MIN_PLX_SNR, MK_MAX, MK_MIN, OutOfRangeError, Result, Summary,
                   check_inputs, estimate, relation)
from .table import estimate_table

__version__ = "1.0.0"
__all__ = ["estimate", "estimate_table", "relation", "check_inputs", "OutOfRangeError", "Result", "Summary",
           "LIMITS", "MK_MIN", "MK_MAX", "MIN_PLX_SNR", "MAX_KS_ERR", "MAX_OUTSIDE"]
