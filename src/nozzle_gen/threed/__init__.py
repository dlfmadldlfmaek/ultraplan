"""3D (non-axisymmetric) nozzle generation subpackage.

Contour shape: (N_THETA, N_X) field of radii r(theta, x).
"""

NTHETA = 16
NX = 128
PARAM_DIM_3D = 15

# 12 base params (same indices as 1D) plus:
# [12] scarf_angle_deg     — exit-plane tilt about y-axis
# [13] lobe_count          — integer number of lobes around theta (0 if none)
# [14] lobe_amp_max        — peak fractional radius perturbation at exit
PARAM_NAMES_3D = [
    "throat_radius",
    "expansion_ratio",
    "chamber_radius",
    "chamber_length",
    "convergence_angle_deg",
    "initial_divergence_angle_deg",
    "exit_angle_deg",
    "nozzle_length",
    "type_axisym",
    "type_scarfed",
    "type_lobed",
    "reserved",
    "scarf_angle_deg",
    "lobe_count",
    "lobe_amp_max",
]

IDX_THROAT_R = 0
IDX_EPS = 1
IDX_CHAMBER_R = 2
IDX_CHAMBER_L = 3
IDX_CONV_ANG = 4
IDX_INIT_DIV_ANG = 5
IDX_EXIT_ANG = 6
IDX_NOZZLE_LEN = 7
IDX_TYPE_START = 8
IDX_SCARF = 12
IDX_LOBE_K = 13
IDX_LOBE_AMP = 14
