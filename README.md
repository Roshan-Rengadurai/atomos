# Atomos

An interactive 2D Lennard-Jones molecular dynamics simulator with real-time visualization and phase transition observation.

Simulate hundreds of particles interacting via the Lennard-Jones potential and watch them transition between solid, liquid, and gas phases — live.

## Features

- **Real-time visualization** — 60 FPS rendering with particle trails and velocity arrows
- **Phase presets** — instantly switch to solid (T=0.4), liquid (T=1.0), or gas (T=3.0) in reduced units
- **Interactive temperature control** — heat/cool with keyboard or drag the temperature slider
- **NVT / NVE ensemble** — toggle between thermostatted and energy-conserving runs
- **Data logging** — record thermodynamic observables and export as CSV
- **Flash-freeze** — quench the system to T≈0.05 to observe glassy states
- **Add/remove particles** at runtime
- **Optimized force kernel** — Verlet neighbor list for O(N) force computation

## Physics

| Component | Method |
|-----------|--------|
| Interaction potential | Lennard-Jones with cutoff at 2.5σ and energy shift |
| Time integrator | Velocity-Verlet (symplectic, O(dt⁴)) |
| Boundary conditions | Periodic (minimum image convention) |
| Thermostat | Velocity rescaling (NVT ensemble) |
| Units | Lennard-Jones reduced units (ε = σ = m = k_B = 1) |

Default setup: 256 particles on a 16×16 square lattice in a 30×30 box, dt = 0.005.

## Installation

Requires Python 3.10+ and pip.

```bash
git clone https://github.com/Roshan-Rengadurai/atomos.git
cd atomos
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install numpy pygame-ce
python main.py
```

## Controls

### Keyboard

| Key | Action |
|-----|--------|
| `Space` | Pause / resume |
| `H` | Heat (hold to ramp up temperature) |
| `C` | Cool (hold to ramp down temperature) |
| `A` | Add particle |
| `D` | Remove particle |
| `1` | Set solid phase (T = 0.4) |
| `2` | Set liquid phase (T = 1.0) |
| `3` | Set gas phase (T = 3.0) |
| `E` | Toggle thermostat (NVT ↔ NVE) |
| `V` | Toggle velocity arrows |
| `T` | Toggle particle trails |
| `F` | Flash-freeze (quench to T ≈ 0.05) |
| `L` | Start / stop data logging |
| `X` | Export logged data to CSV |
| `R` | Reset simulation |
| `↑` / `↓` | Speed up / slow down simulation |
| `Q` / `Esc` | Quit |

### Mouse

| Action | Effect |
|--------|--------|
| Click in simulation panel | Add particle at cursor position |
| Drag temperature slider | Adjust target temperature |

## Output

When logging is enabled (`L`), the simulator records one row per step. Exporting (`X`) saves a CSV with these columns:

| Column | Description |
|--------|-------------|
| `step` | Simulation step number |
| `T_measured` | Instantaneous kinetic temperature |
| `T_target` | Thermostat target temperature |
| `KE` | Total kinetic energy |
| `PE` | Total potential energy |
| `E_total` | Total energy (KE + PE) |
| `particles` | Number of particles |
| `phase` | Phase label (SOLID / LIQUID / GAS) |

## Project Structure

```
atomos/
├── main.py          # Entry point and event loop
├── simulation.py    # MD orchestrator (one timestep)
├── particles.py     # Particle state (NumPy arrays)
├── forces.py        # LJ force kernel + Verlet neighbor list
├── integrator.py    # Velocity-Verlet integrator
├── thermostat.py    # Velocity-rescaling thermostat
├── renderer.py      # Pygame visualization and UI
├── logger.py        # Data recording and CSV export
└── config.py        # All simulation and rendering constants
```

## Tech Stack

- [Python 3](https://www.python.org/)
- [NumPy](https://numpy.org/) — vectorized particle data and force computation
- [Pygame-CE](https://pyga.me/) — window management, rendering, and input handling
