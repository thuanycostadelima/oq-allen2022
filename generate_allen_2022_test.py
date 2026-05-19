"""
Generating test CSV files for the Allen (2022) GMM.

Imports functional forms and coefficients directly from allen_2022_r2.py.

The scenarios cover a grid of parameter combinations, change this accordingly:

    1. Distance grid: SA vs Rhypo (Figure 11 style, paper p. 1053)
       Mw 6.0, 7.0, 8.0 x Rhypo 400-1500 km, depth 150 km, Vs30 760 m/s

    2. Depth grid: SA vs period for different depths (Figure 13 style, paper p. 1055)
       Mw 7.3, Rhypo 600 km, Vs30 760 m/s, depths 50-500 km

    3. Site grid: SA vs Vs30
       Mw 7.0, Rhypo 600 km, depth 150 km, Vs30 250-1500 m/s

    4. Bug fix check: depth out-of-range values anchored to [10, 500] km
       Mw 7.0, Rhypo 600 km, Vs30 760 m/s, depths 5 and 600 km

Usage
-----
    python generate_allen_2022_test.py

Output
------
    allen_2022_test.csv

Reference
---------
    Allen, T. I. (2022). A far-field ground-motion model for the North Australian
    Craton from plate-margin earthquakes. Bull. Seismol. Soc. Am. 112, 1041-1059,
    doi: 10.1785/0120210191.
"""

import csv
import numpy as np
from openquake.hazardlib.imt import PGA, SA

from allen_2022_r2 import (
    _get_distance_scaling,
    _get_magnitude_scaling,
    _get_depth_scaling,
    _get_near_source_correction,
    _get_site_scaling,
    Allen2022,
)


IMTS = {
    "pga": PGA(),
    "0.1": SA(0.1),
    "0.2": SA(0.2),
    "0.5": SA(0.5),
    "1.0": SA(1.0),
    "2.0": SA(2.0),
    "3.0": SA(3.0),
}


def make_scenarios():
    scenarios = []

    # 1. Distance grid
    for mag in [6.0, 7.0, 8.0]:
        for rhypo in np.logspace(np.log10(400.), np.log10(1500.), 20):
            label = f"dist_M{mag:.1f}_R{rhypo:.0f}_h150_Vs760"
            scenarios.append((label, mag, round(rhypo, 2), 150., 760.))

    # 2. Depth grid
    for depth in [50., 100., 150., 200., 300., 500.]:
        label = f"depth_M7.3_R600_h{depth:.0f}_Vs760"
        scenarios.append((label, 7.3, 600., depth, 760.))

    # 3. Site grid
    for vs30 in [250., 400., 600., 760., 1000., 1500.]:
        label = f"site_M7.0_R600_h150_Vs{vs30:.0f}"
        scenarios.append((label, 7.0, 600., 150., vs30))

    # 4. Checking the anchored depths
    for depth in [5., 600.]:
        label = f"bugfix_M7.0_R600_h{depth:.0f}_Vs760_anchored"
        scenarios.append((label, 7.0, 600., depth, 760.))

    return scenarios


SCENARIOS = make_scenarios()

def compute_row(label, mag, rhypo, depth, vs30):
    mag_a   = np.atleast_1d(float(mag))
    rhypo_a = np.atleast_1d(float(rhypo))
    depth_a = np.atleast_1d(float(depth))
    vs30_a  = np.atleast_1d(float(vs30))

    row = [label, mag, rhypo, depth, vs30]
    for imt_label, imt in IMTS.items():
        C = Allen2022.COEFFS[imt]
        ln_y = (
            _get_distance_scaling(C, rhypo_a)
            + _get_magnitude_scaling(C, mag_a)
            + _get_depth_scaling(C, depth_a)
            + _get_near_source_correction(C, rhypo_a)
            + _get_site_scaling(C, vs30_a)
        )[0]
        row += [f"{ln_y:.4f}", f"{np.exp(ln_y):.6e}",
                f"{C['sigma']:.4f}", f"{C['tau']:.4f}", f"{C['phi']:.4f}"]
    return row


def build_header():
    header = ["scenario", "mag", "rhypo_km", "hypo_depth_km", "vs30_ms"]
    for imt_label in IMTS:
        header += [f"SA({imt_label})_lnY", f"SA({imt_label})_Y_g",
                   f"SA({imt_label})_sigma", f"SA({imt_label})_tau",
                   f"SA({imt_label})_phi"]
    return header


def main():
    outpath = "allen_2022_test.csv"
    with open(outpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(build_header())
        for scenario in SCENARIOS:
            w.writerow(compute_row(*scenario))
    print(f"Written: {outpath}  ({len(SCENARIOS)} scenarios)")


if __name__ == "__main__":
    main()
