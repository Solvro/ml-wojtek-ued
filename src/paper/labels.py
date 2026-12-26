ROBOT_LABEL = {
    "wojtek": "W01-TEK",
    "go1": "Go1",
    "barkour": "Barkour vB",
    "spot": "Spot",
    "go2": "Go2",
    "lite3": "Lite3",
    "anymal_c": "ANYmal C",
    "a1": "A1",
    "b2": "B2",
    "a2": "A2",
}
METHODS = {
    "dr": "DR",
    "dr_easy": "DR-easy",
    "dr_mixed": "DR-mixed",
    "terrain_cl": "Terrain-CL",
    # diagnostic controls of Terrain-CL (training/controls.py)
    "cl_static": "Static DR",
    "cl_scheduled": "Scheduled DR",
    "cl_matched": "Matched-Schedule",
    "cl_yoked": "Yoked-CL",
    "plr": r"PLR$^{\perp}$",
    "sfl": "SFL",
    "accel": "ACCEL",
    "accel_grow": "ACCEL-grow",
    "accel_sfl": "ACCEL-SFL",
    "accel_lp": "ACCEL-LP",
    "accel_cenie": "ACCEL-CENIE",
    "traced": "TRACED",
    "ncc": "NCC",
    "doraemon": "DORAEMON",
    "path": "PATH",
    "rsdr": "RSDR",
    "qd": "QD",
    "qd_nobalance": "QD-noBal",
    "qd_nostep": "QD-noStep",
    "qd_travel": "QD-travel",
    "qd_cross": "QD-cross",
    "qd_sae": "QD-SAE",
    "qd_aurora": "QD-AURORA",
    "qd_sae_detrend": "QD-SAE-detrend",
    "paired": "PAIRED",
    "paired_uni": "PAIRED+UniBC",
    "paired_bi": "PAIRED+BiBC",
    "paired_evo": "PAIRED+Evo",
}


def method_label(method: str) -> str:
    return METHODS.get(method, method.replace("_", r"\_"))


def method_order(methods: set[str]) -> list[str]:
    known = [m for m in METHODS if m in methods]
    return known + sorted(methods - set(METHODS))
