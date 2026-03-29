# renderer.py — Pygame window, particle rendering, and HUD panel

import math
import pygame
import pygame.freetype
import numpy as np
from collections import deque
from config import (
    WINDOW_WIDTH, WINDOW_HEIGHT, SIM_PANEL_SIZE, UI_PANEL_WIDTH,
    SCALE, PARTICLE_RADIUS_PX,
    COLOR_COLD, COLOR_HOT, COLOR_BACKGROUND, COLOR_UI_BG,
    COLOR_PANEL_BORDER, COLOR_SEPARATOR,
    COLOR_TEXT, COLOR_ACCENT, COLOR_DIM, TRAIL_LENGTH,
    T_GAS, T_SOLID, T_LIQUID, T_SLIDER_MIN, T_SLIDER_MAX,
)
from particles import ParticleState

PAD       = 13
ROW_H     = 18
COL_VAL   = 145
VEL_SCALE = 7.0

EDIT_BORDER_IDLE   = (40, 45, 70)
EDIT_BORDER_ACTIVE = (100, 215, 160)
EDIT_BG_ACTIVE     = (18, 30, 26)
EDIT_BG_SELECTED   = (20, 50, 38)
EDIT_COL_SELECTED  = (160, 255, 210)

APP_NAME = "Atomos"


def _make_icon() -> pygame.Surface:
    """
    64×64 window icon: one hot (orange) particle in the centre,
    six cold (blue) particles in a hexagonal ring — the solid-phase
    lattice structure the simulation naturally forms.
    """
    SIZE = 64
    icon = pygame.Surface((SIZE, SIZE), pygame.SRCALPHA)
    icon.fill((0, 0, 0, 0))
    cx, cy = SIZE // 2, SIZE // 2
    pygame.draw.circle(icon, (9, 10, 20), (cx, cy), SIZE // 2)
    RING_R  = 20
    COLD_C  = (50, 100, 220)
    COLD_HI = (110, 165, 255)
    for i in range(6):
        angle = i * math.pi / 3 - math.pi / 6
        px = cx + int(RING_R * math.cos(angle))
        py = cy + int(RING_R * math.sin(angle))
        pygame.draw.circle(icon, (COLD_C[0]>>2, COLD_C[1]>>2, COLD_C[2]>>2), (px, py), 8)
        pygame.draw.circle(icon, COLD_C,  (px, py), 5)
        pygame.draw.circle(icon, COLD_HI, (px, py), 2)
    pygame.draw.circle(icon, (90, 30, 10),    (cx, cy), 12)
    pygame.draw.circle(icon, (255, 110, 30),  (cx, cy),  8)
    pygame.draw.circle(icon, (255, 210, 140), (cx, cy),  3)
    return icon


class Renderer:
    """
    Layout:  [ 700px simulation area | 1px border | 299px HUD ]

    T-target slider
    ---------------
    Horizontal draggable slider replaces the T-target editable row.
    Phase tick marks (S / L / G) are drawn on the track.
    slider_rects["t_target"] (HUD coordinates) is populated each frame
    so main.py can detect mouse-down and mouse-drag events.

    Editable text fields
    --------------------
    "Particles" is still click-to-type.  Supports Ctrl+A (select all),
    Ctrl+C (copy), Ctrl+V (paste), Ctrl+X (cut), Ctrl+Z (undo).
    click_regions["particles"] is in HUD coordinates.

    Clipboard
    ---------
    get_clipboard() / set_clipboard() wrap pygame.scrap for the
    Ctrl-key shortcuts.  If scrap is unavailable they silently no-op.
    """

    def __init__(self):
        pygame.init()
        pygame.freetype.init()

        pygame.display.set_icon(_make_icon())
        pygame.display.set_caption(f"{APP_NAME}  —  Lennard-Jones Molecular Dynamics")

        try:
            self.screen = pygame.display.set_mode(
                (WINDOW_WIDTH, WINDOW_HEIGHT), vsync=1
            )
        except Exception:
            self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))

        # Clipboard (pygame.scrap must be initialised after set_mode)
        try:
            pygame.scrap.init()
            self._scrap_ok = True
        except Exception:
            self._scrap_ok = False

        self.sim_surf = pygame.Surface((SIM_PANEL_SIZE, SIM_PANEL_SIZE))
        self.hud_surf = pygame.Surface((UI_PANEL_WIDTH, WINDOW_HEIGHT))
        self.clock    = pygame.time.Clock()

        self.ft_tiny  = pygame.freetype.SysFont("monospace", 10)
        self.ft_small = pygame.freetype.SysFont("monospace", 11)
        self.ft_bold  = pygame.freetype.SysFont("monospace", 13, bold=True)
        self.ft_title = pygame.freetype.SysFont("monospace", 14, bold=True)

        self._ke_lo: float = 0.0
        self._ke_hi: float = 2.0

        self.trails: dict[int, deque] = {}
        self.trails_enabled = False
        self.show_vel       = False

        self._energy_hist: deque = deque(maxlen=220)

        # Populated each draw_frame; main.py uses these for hit-testing
        self.click_regions:  dict[str, pygame.Rect] = {}   # text fields (HUD coords)
        self.slider_rects:   dict[str, pygame.Rect] = {}   # sliders     (HUD coords)

    # ------------------------------------------------------------------
    # Clock / clipboard helpers
    # ------------------------------------------------------------------

    def get_dt(self) -> float:
        """Seconds elapsed since the last clock.tick() call."""
        return self.clock.get_time() / 1000.0

    def get_clipboard(self) -> str:
        """Return the current clipboard text, stripped of null bytes."""
        if not self._scrap_ok:
            return ""
        try:
            data = pygame.scrap.get(pygame.SCRAP_TEXT)
            if data:
                return data.decode("utf-8", errors="ignore").rstrip("\x00\r\n")
        except Exception:
            pass
        return ""

    def set_clipboard(self, text: str) -> None:
        """Write text to the system clipboard."""
        if not self._scrap_ok:
            return
        try:
            pygame.scrap.put(pygame.SCRAP_TEXT, text.encode("utf-8"))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public draw interface
    # ------------------------------------------------------------------

    def draw_frame(
        self,
        state:          ParticleState,
        pe:             float,
        t_target:       float,
        step:           int,
        paused:         bool,
        nve_mode:       bool,
        speed_lbl:      str,
        active_field:   str | None,
        edit_buffer:    str,
        field_selected: bool,
        log_recording:  bool,
        log_count:      int,
        export_msg:     str,
    ) -> None:
        fps = self.clock.get_fps()
        self._draw_sim(state)
        self.click_regions.clear()
        self.slider_rects.clear()
        self._draw_hud(
            state, pe, t_target, fps, step,
            paused, nve_mode, speed_lbl,
            active_field, edit_buffer, field_selected,
            log_recording, log_count, export_msg,
        )
        self.screen.fill(COLOR_BACKGROUND)
        self.screen.blit(self.sim_surf, (0, 0))
        pygame.draw.line(
            self.screen, COLOR_PANEL_BORDER,
            (SIM_PANEL_SIZE, 0), (SIM_PANEL_SIZE, WINDOW_HEIGHT)
        )
        self.screen.blit(self.hud_surf, (SIM_PANEL_SIZE + 1, 0))
        pygame.display.flip()
        self._energy_hist.append(state.total_ke + pe)

    def tick(self) -> None:
        self.clock.tick(240)

    def toggle_trails(self)     -> None: self.trails_enabled = not self.trails_enabled; self.trails.clear()
    def toggle_vel_arrows(self) -> None: self.show_vel = not self.show_vel
    def clear_trails(self)      -> None: self.trails.clear()

    # ------------------------------------------------------------------
    # Simulation panel
    # ------------------------------------------------------------------

    def _sim_to_screen(self, pos: np.ndarray) -> np.ndarray:
        sx = pos[:, 0] * SCALE
        sy = SIM_PANEL_SIZE - pos[:, 1] * SCALE
        return np.stack([sx, sy], axis=1).astype(np.int32)

    def _ke_to_color(self, ke: np.ndarray) -> np.ndarray:
        lo, hi = float(np.min(ke)), float(np.max(ke))
        self._ke_lo = 0.93 * self._ke_lo + 0.07 * lo
        self._ke_hi = 0.93 * self._ke_hi + 0.07 * hi
        span = max(self._ke_hi - self._ke_lo, 1e-6)
        t    = np.clip((ke - self._ke_lo) / span, 0.0, 1.0)
        cold = np.array(COLOR_COLD, dtype=np.float32)
        hot  = np.array(COLOR_HOT,  dtype=np.float32)
        return np.clip(cold + t[:, np.newaxis] * (hot - cold), 0, 255).astype(np.uint8)

    def _draw_sim(self, state: ParticleState) -> None:
        self.sim_surf.fill(COLOR_BACKGROUND)
        if state.n == 0:
            return
        spos   = self._sim_to_screen(state.pos)
        colors = self._ke_to_color(state.ke)
        if self.trails_enabled:
            self._draw_trails(spos, colors, state.n)
        r, rg = PARTICLE_RADIUS_PX, PARTICLE_RADIUS_PX + 3
        for i in range(state.n):
            cx, cy = int(spos[i, 0]), int(spos[i, 1])
            cr, cg, cb = int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])
            pygame.draw.circle(self.sim_surf, (cr>>2, cg>>2, cb>>2), (cx, cy), rg)
            pygame.draw.circle(self.sim_surf, (cr, cg, cb),          (cx, cy), r)
        if self.show_vel:
            self._draw_velocity_arrows(state, spos)

    def _draw_velocity_arrows(self, state: ParticleState, spos: np.ndarray) -> None:
        for i in range(state.n):
            vx, vy = float(state.vel[i, 0]), float(state.vel[i, 1])
            sx, sy = int(spos[i, 0]), int(spos[i, 1])
            ex = sx + int(vx * VEL_SCALE)
            ey = sy - int(vy * VEL_SCALE)
            if ex != sx or ey != sy:
                pygame.draw.line(self.sim_surf, (230, 230, 230), (sx, sy), (ex, ey), 1)

    def _draw_trails(self, spos: np.ndarray, colors: np.ndarray, n: int) -> None:
        for k in [k for k in self.trails if k >= n]:
            del self.trails[k]
        for i in range(n):
            if i not in self.trails:
                self.trails[i] = deque(maxlen=TRAIL_LENGTH)
            self.trails[i].append((int(spos[i, 0]), int(spos[i, 1])))
            pts = list(self.trails[i])
            if len(pts) < 2:
                continue
            total = len(pts)
            c = (int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2]))
            for k in range(1, total):
                f = k / total
                pygame.draw.line(
                    self.sim_surf,
                    (int(c[0]*f*0.55), int(c[1]*f*0.55), int(c[2]*f*0.55)),
                    pts[k-1], pts[k], 1,
                )

    # ------------------------------------------------------------------
    # HUD primitives
    # ------------------------------------------------------------------

    def _hline(self, y: int) -> None:
        pygame.draw.line(
            self.hud_surf, COLOR_SEPARATOR,
            (PAD, y), (UI_PANEL_WIDTH - PAD, y),
        )

    def _chip(self, text: str, color: tuple, x: int, y: int) -> int:
        surf, rect = self.ft_small.render(text, color)
        w, h = rect.width + 12, rect.height + 6
        bg   = (max(color[0]-160, 14), max(color[1]-160, 14), max(color[2]-160, 14))
        pygame.draw.rect(self.hud_surf, bg,    (x, y, w, h), border_radius=4)
        pygame.draw.rect(self.hud_surf, color, (x, y, w, h), 1, border_radius=4)
        self.hud_surf.blit(surf, (x+6, y+3))
        return w + 5

    def _row(self, label: str, value: str, y: int,
             val_color=None, lbl_color=None) -> None:
        self.ft_small.render_to(self.hud_surf, (PAD, y),     label, lbl_color or COLOR_DIM)
        self.ft_small.render_to(self.hud_surf, (COL_VAL, y), value, val_color or COLOR_TEXT)

    def _slider(self, label: str, value: float, y: int, field_name: str,
                lo: float, hi: float, color: tuple) -> int:
        """
        Draw a horizontal slider with phase tick marks.

        Track spans PAD → UI_PANEL_WIDTH-PAD.  A filled bar shows the
        current value; a circle thumb sits at the value position.
        Tiny 'S', 'L', 'G' ticks mark the solid, liquid, and gas
        temperature boundaries so the user can gauge the phase visually.

        Registers hit rect in self.slider_rects[field_name] (HUD coords).
        Returns the y coordinate to continue drawing below the slider.
        """
        track_x = PAD
        track_y = y + ROW_H + 2
        track_w = UI_PANEL_WIDTH - PAD * 2
        track_h = 5

        # Label + current value
        self.ft_small.render_to(self.hud_surf, (PAD, y),     label,          COLOR_DIM)
        self.ft_small.render_to(self.hud_surf, (COL_VAL, y), f"{value:.4f}", color)

        # Track background
        pygame.draw.rect(self.hud_surf, (22, 25, 44),
                         (track_x, track_y, track_w, track_h), border_radius=3)

        # Filled portion
        frac   = max(0.0, min((value - lo) / (hi - lo), 1.0))
        fill_w = max(track_h, int(frac * track_w))
        pygame.draw.rect(self.hud_surf, color,
                         (track_x, track_y, fill_w, track_h), border_radius=3)

        # Phase tick marks at T_SOLID, T_LIQUID, T_GAS
        for t_val, lbl in [(T_SOLID, "S"), (T_LIQUID, "L"), (T_GAS, "G")]:
            tx = track_x + int((t_val - lo) / (hi - lo) * track_w)
            pygame.draw.line(self.hud_surf, (65, 72, 105),
                             (tx, track_y - 2), (tx, track_y + track_h + 2))
            self.ft_tiny.render_to(self.hud_surf, (tx - 2, track_y + track_h + 4), lbl, COLOR_DIM)

        # Thumb
        thumb_x = track_x + int(frac * track_w)
        thumb_y = track_y + track_h // 2
        pygame.draw.circle(self.hud_surf, (195, 205, 230), (thumb_x, thumb_y), 7)
        pygame.draw.circle(self.hud_surf, color,            (thumb_x, thumb_y), 5)

        # Interactive hit area (wider than track for easy grabbing)
        hit = pygame.Rect(track_x, track_y - 8, track_w, track_h + 20)
        self.slider_rects[field_name] = hit

        return track_y + track_h + 18   # y after slider + tick labels

    def _editable_row(
        self,
        label:          str,
        value:          str,
        y:              int,
        field_name:     str,
        active_field:   str | None,
        edit_buffer:    str,
        field_selected: bool = False,
        val_color=None,
    ) -> None:
        """
        Two-column row with a click-to-edit value box.

        States
        ------
        idle      — subtle border hints the field is editable
        active    — accent border + tinted bg + blinking cursor (|)
        selected  — bright bg (Ctrl+A) signals all text is highlighted;
                    next keypress replaces the entire buffer
        """
        is_active   = active_field == field_name
        is_selected = is_active and field_selected

        if is_selected:
            display = edit_buffer
            txt_col = EDIT_COL_SELECTED
        elif is_active:
            display = edit_buffer + "|"
            txt_col = EDIT_BORDER_ACTIVE
        else:
            display = value
            txt_col = val_color or COLOR_TEXT

        self.ft_small.render_to(self.hud_surf, (PAD, y), label, COLOR_DIM)

        box = pygame.Rect(COL_VAL - 3, y - 2, UI_PANEL_WIDTH - COL_VAL - PAD + 3, 16)
        if is_selected:
            pygame.draw.rect(self.hud_surf, EDIT_BG_SELECTED, box, border_radius=3)
        elif is_active:
            pygame.draw.rect(self.hud_surf, EDIT_BG_ACTIVE, box, border_radius=3)
        pygame.draw.rect(
            self.hud_surf,
            EDIT_BORDER_ACTIVE if is_active else EDIT_BORDER_IDLE,
            box, 1, border_radius=3,
        )
        self.ft_small.render_to(self.hud_surf, (COL_VAL, y), display, txt_col)
        self.click_regions[field_name] = box

    def _ctrl(self, key: str, desc: str, y: int) -> None:
        self.ft_small.render_to(self.hud_surf, (PAD, y),      key,  COLOR_ACCENT)
        self.ft_small.render_to(self.hud_surf, (PAD + 55, y), desc, COLOR_DIM)

    # ------------------------------------------------------------------
    # HUD panel
    # ------------------------------------------------------------------

    def _draw_hud(
        self,
        state:          ParticleState,
        pe:             float,
        t_target:       float,
        fps:            float,
        step:           int,
        paused:         bool,
        nve_mode:       bool,
        speed_lbl:      str,
        active_field:   str | None,
        edit_buffer:    str,
        field_selected: bool,
        log_recording:  bool,
        log_count:      int,
        export_msg:     str,
    ) -> None:
        self.hud_surf.fill(COLOR_UI_BG)
        ke     = state.total_ke
        t_inst = state.temperature

        if t_target < 0.65:
            phase, ph_col = "SOLID",  (90,  150, 255)
        elif t_target < 1.8:
            phase, ph_col = "LIQUID", (70,  210, 165)
        else:
            phase, ph_col = "GAS",    (255, 150,  55)

        y = 12

        # Title
        self.ft_title.render_to(self.hud_surf, (PAD, y), APP_NAME.upper(), COLOR_ACCENT)
        y += 20; self._hline(y); y += 8

        # Status chips
        x = PAD
        x += self._chip("NVE" if nve_mode else "NVT",
                         (255, 200, 80) if nve_mode else (100, 215, 160), x, y)
        x += self._chip("PAUSED" if paused else "LIVE",
                         (255, 180, 60) if paused else (120, 200, 120), x, y)
        x += self._chip(speed_lbl, (160, 160, 220), x, y)
        if log_recording:
            self._chip(f"REC {log_count}", (255, 80, 80), x, y)
        y += 22; self._hline(y); y += 8

        # Performance
        self._row("step", f"{step:>10,}", y); y += ROW_H
        self._row("fps",  f"{fps:>10.1f}", y); y += ROW_H + 3
        self._hline(y); y += 8

        # Thermodynamics
        self.ft_tiny.render_to(self.hud_surf, (PAD, y), "THERMODYNAMICS", COLOR_DIM); y += 14
        self._row("phase",       f"{phase:>10}",      y, val_color=ph_col);    y += ROW_H
        self._row("T  measured", f"{t_inst:>7.4f}",   y);                      y += ROW_H

        # T target — draggable slider (range T_SLIDER_MIN to T_SLIDER_MAX)
        # Phase tick marks S / L / G are drawn on the track.
        # Drag left/right to change temperature; NVE mode dims the slider.
        slider_color = COLOR_ACCENT if not nve_mode else COLOR_DIM
        y = self._slider("T  target", t_target, y, "t_target",
                         T_SLIDER_MIN, T_SLIDER_MAX, slider_color)
        y += 6; self._hline(y); y += 8

        # Energy
        self.ft_tiny.render_to(self.hud_surf, (PAD, y), "ENERGY", COLOR_DIM); y += 14
        # KE = ½mv² summed over all particles — thermal motion.
        self._row("kinetic",   f"{ke:>10.3f}",    y); y += ROW_H
        # PE = Lennard-Jones pair potential — interaction energy.
        self._row("potential", f"{pe:>10.3f}",    y); y += ROW_H
        # Total E = KE + PE.  Flat in NVE mode; fluctuates in NVT.
        self._row("total",     f"{ke+pe:>10.3f}", y, val_color=COLOR_ACCENT); y += ROW_H + 3
        self._hline(y); y += 8

        # System
        self.ft_tiny.render_to(self.hud_surf, (PAD, y), "SYSTEM", COLOR_DIM); y += 14
        # Particles is editable: click the value box and type a count.
        # Ctrl+A selects all, Ctrl+C copies, Ctrl+V pastes, Ctrl+X cuts, Ctrl+Z undoes.
        self._editable_row(
            "particles", str(state.n), y,
            "particles", active_field, edit_buffer, field_selected,
        )
        y += ROW_H + 3; self._hline(y); y += 8

        # Controls
        self.ft_tiny.render_to(self.hud_surf, (PAD, y), "CONTROLS", COLOR_DIM); y += 14
        controls = [
            ("SPACE",  "pause / resume"),
            ("H / C",  "heat · cool  (hold)"),
            ("A / D",  "add · remove  (hold)"),
            ("CLICK",  "place particle"),
            ("E",      "energy lock  (NVE)"),
            ("V",      "velocity arrows"),
            ("F",      "flash freeze"),
            ("^ / v",  "faster · slower"),
            ("L",      "record log"),
            ("X",      "export log now"),
            ("1 2 3",  "solid · liquid · gas"),
            ("R",      "reset lattice"),
            ("Q",      "quit"),
        ]
        for key_str, desc in controls:
            self._ctrl(key_str, desc, y); y += 14

        # Context blurb
        y += 2; self._hline(y); y += 6
        if export_msg:
            self.ft_tiny.render_to(self.hud_surf, (PAD, y), export_msg, (100, 215, 160))
        elif active_field == "particles":
            hints = [
                "Type count, Enter to apply.",
                "Ctrl+A/C/V/X/Z supported.",
            ]
            for hint in hints:
                self.ft_tiny.render_to(self.hud_surf, (PAD, y), hint, COLOR_ACCENT); y += 13
            self.ft_tiny.render_to(self.hud_surf, (PAD, y), "Esc: cancel", COLOR_DIM)
        elif nve_mode:
            self.ft_tiny.render_to(self.hud_surf, (PAD, y), "NVE: thermostat off.",  (255, 200, 80)); y += 13
            self.ft_tiny.render_to(self.hud_surf, (PAD, y), "Energy is conserved.",  (255, 200, 80))
        else:
            self.ft_tiny.render_to(self.hud_surf, (PAD, y), "NVT: thermostat on.",   (100, 200, 150)); y += 13
            self.ft_tiny.render_to(self.hud_surf, (PAD, y), "Controls temperature.", (100, 200, 150))

        self._draw_sparkline()

    def _draw_sparkline(self) -> None:
        """
        Total energy E(t) sparkline.
        Should be nearly flat in NVE mode (energy conserved).
        """
        hist = list(self._energy_hist)
        if len(hist) < 2:
            return
        gh = 38; gw = UI_PANEL_WIDTH - PAD * 2
        gy = WINDOW_HEIGHT - gh - PAD; gx = PAD
        pygame.draw.rect(self.hud_surf, (16, 18, 32), (gx, gy, gw, gh), border_radius=3)
        lo, hi = min(hist), max(hist)
        span   = hi - lo if hi != lo else 1.0
        pts    = [
            (gx + int(i / (len(hist)-1) * gw),
             gy + gh - 1 - int((e - lo) / span * (gh - 2)))
            for i, e in enumerate(hist)
        ]
        pygame.draw.lines(self.hud_surf, COLOR_ACCENT, False, pts, 1)
        self.ft_tiny.render_to(self.hud_surf, (gx+4, gy+4), "total energy E(t)", COLOR_DIM)
