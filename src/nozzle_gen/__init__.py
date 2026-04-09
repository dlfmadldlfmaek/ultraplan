"""Rocket nozzle generative design package."""

__version__ = "0.1.0"

PARAM_DIM = 12
CONTOUR_LEN = 128

# Parameter vector layout:
# [0] throat_radius
# [1] expansion_ratio
# [2] chamber_radius
# [3] chamber_length
# [4] convergence_angle_deg
# [5] initial_divergence_angle_deg
# [6] exit_angle_deg
# [7] nozzle_length
# [8] type_conical
# [9] type_rao
# [10] type_tic
# [11] reserved (set to 0)
PARAM_NAMES = [
    "throat_radius",
    "expansion_ratio",
    "chamber_radius",
    "chamber_length",
    "convergence_angle_deg",
    "initial_divergence_angle_deg",
    "exit_angle_deg",
    "nozzle_length",
    "type_conical",
    "type_rao",
    "type_tic",
    "reserved",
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
