# config.py — All simulation constants in LJ reduced units (ε=σ=m=k_B=1)

# --- Window layout ---
WINDOW_WIDTH: int = 1000
WINDOW_HEIGHT: int = 700
SIM_PANEL_SIZE: int = 700       # square simulation area (left)
UI_PANEL_WIDTH: int = 300       # HUD panel (right)
FPS_TARGET: int = 60

# --- Simulation box ---
BOX_SIZE: float = 30.0          # L x L periodic box in LJ units

# --- Particles ---
N_INITIAL: int = 256            # 16x16 square lattice
MASS: float = 1.0

# --- Lennard-Jones potential ---
SIGMA: float = 1.0
EPSILON: float = 1.0
R_CUT: float = 2.5              # cutoff radius in units of sigma
R_CUT_SQ: float = R_CUT ** 2
# Shift correction so V(r_cut) = 0, preventing energy discontinuities
V_SHIFT: float = 4.0 * ((1.0 / R_CUT) ** 12 - (1.0 / R_CUT) ** 6)

# --- Verlet neighbor list ---
SKIN: float = 0.5               # extra shell beyond r_cut
R_LIST: float = R_CUT + SKIN
R_LIST_SQ: float = R_LIST ** 2
REBUILD_CHECK_INTERVAL: int = 10  # check every N steps

# --- Integration ---
DT: float = 0.005               # timestep in reduced time units

# --- Thermostat ---
T_INITIAL: float = 0.5
T_SOLID: float = 0.4
T_LIQUID: float = 1.0
T_GAS: float = 3.0
THERMOSTAT_INTERVAL: int = 20
DELTA_T_STEP: float = 0.1       # temperature change per H/C keypress

# --- T-target slider range ---
T_SLIDER_MIN: float = 0.01
T_SLIDER_MAX: float = 5.0

# --- Rendering ---
SCALE: float = SIM_PANEL_SIZE / BOX_SIZE   # pixels per LJ unit
PARTICLE_RADIUS_PX: int = 4

# Trails
TRAIL_LENGTH: int = 30

# Colors (RGB)
COLOR_COLD: tuple = (60, 120, 255)
COLOR_HOT: tuple = (255, 70, 50)
COLOR_BACKGROUND: tuple = (7, 8, 16)
COLOR_UI_BG: tuple = (11, 12, 22)
COLOR_PANEL_BORDER: tuple = (38, 44, 75)
COLOR_SEPARATOR: tuple = (28, 32, 55)
COLOR_TEXT: tuple = (195, 200, 225)
COLOR_ACCENT: tuple = (100, 215, 160)
COLOR_DIM: tuple = (80, 88, 115)
