#!/usr/bin/env python3
# main.py — Event loop and entry point

import sys
import time
import subprocess
import numpy as np
import pygame
from simulation import MDSimulation
from renderer import Renderer
from logger import SimLogger
from config import T_SOLID, T_LIQUID, T_GAS, SIM_PANEL_SIZE, SCALE, T_SLIDER_MIN, T_SLIDER_MAX

# ---------------------------------------------------------------------------
# Simulation speed levels (physics steps per rendered frame)
# ^ increases, v decreases.  VSync handles wall-clock pacing.
# ---------------------------------------------------------------------------
SPEED_LEVELS = [1, 2, 3, 5, 8, 12]
SPEED_DEFAULT = 2   # index → 3 steps/frame

# ---------------------------------------------------------------------------
# H / C hold acceleration — time-based so it is frame-rate independent.
#
# The rate follows a quadratic ramp: starts imperceptibly slow, builds
# smoothly over T_HOLD_RAMP_SECS to the maximum rate.  Using time instead
# of frame counts means a 60 Hz and a 240 Hz display feel identical.
#
#   rate(t) = BASE + (t / RAMP)^2 * (MAX - BASE)   [T / second]
#   delta_T  = rate(t) * dt                          [T this frame]
# ---------------------------------------------------------------------------
T_HOLD_BASE_RATE  = 0.001   # T/s at first touch — barely perceptible
T_HOLD_MAX_RATE   = 0.4     # T/s at full ramp — comfortably fast
T_HOLD_RAMP_SECS  = 5.0     # seconds of sustained hold to reach max rate

# A / D particle add/remove — still frame-based (rate is less critical)
ADD_BASE_EVERY   = 24
ADD_MIN_EVERY    = 4
ADD_ACCEL_FRAMES = 120

EXPORT_MSG_FRAMES = 240     # frames to show the export confirmation


def _hold_temp_delta(hold_start: float, dt: float, sign: float) -> float:
    """
    Return the temperature change for this frame given:
      hold_start — time.time() when the key was first pressed
      dt         — frame duration in seconds
      sign       — +1 for heat, -1 for cool
    """
    elapsed = time.time() - hold_start
    t_frac  = min(elapsed / T_HOLD_RAMP_SECS, 1.0)
    rate    = T_HOLD_BASE_RATE + t_frac ** 2 * (T_HOLD_MAX_RATE - T_HOLD_BASE_RATE)
    return sign * rate * dt


def _add_interval(held_frames: int) -> int:
    t = min(held_frames / ADD_ACCEL_FRAMES, 1.0)
    return max(ADD_MIN_EVERY, int(ADD_BASE_EVERY - t * (ADD_BASE_EVERY - ADD_MIN_EVERY)))


def _apply_edit(field: str, buf: str, sim: MDSimulation) -> bool:
    """Parse and apply a typed value.  Returns True on success."""
    try:
        if field == "t_target":
            v = float(buf)
            if v <= 0:
                return False
            sim.set_target_temperature(v)
            return True
        elif field == "particles":
            v = int(buf)
            if v < 1:
                return False
            sim.set_particle_count(v)
            return True
    except ValueError:
        pass
    return False


def _ask_save_path(default_name: str) -> str:
    """
    Show a native macOS save dialog via AppleScript and return the
    chosen path, or '' if the user cancels.

    osascript is always available on macOS and opens the standard Cocoa
    NSSavePanel — no extra packages or Tk compilation required.
    The dialog appears on top of the pygame window automatically.
    If the user omits the .csv extension, it is appended automatically.
    """
    script = (
        f'set p to POSIX path of '
        f'(choose file name with prompt "Save simulation log:" '
        f'default name "{default_name}")\n'
        f'return p'
    )
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode == 0:
            path = result.stdout.strip()
            if path and not path.endswith(".csv"):
                path += ".csv"
            return path
    except Exception:
        pass
    return ""


def _clamp_clipboard_for_field(text: str, field: str) -> str:
    """Strip characters that are invalid for this field's numeric format."""
    allowed = "0123456789." if field == "t_target" else "0123456789"
    return "".join(c for c in text if c in allowed)


def main() -> None:
    sim      = MDSimulation()
    renderer = Renderer()
    logger   = SimLogger()

    step      = 0
    paused    = False
    speed_idx = SPEED_DEFAULT

    # Text field editing state
    active_field    = None   # "particles" | None  (t_target uses slider now)
    edit_buffer     = ""
    field_selected  = False  # True after Ctrl+A — next keypress replaces all
    undo_buffer     = ""     # restored by Ctrl+Z

    # Slider drag state
    dragging_slider      = False
    drag_slider_name     = None   # e.g. "t_target"

    # H / C hold tracking — None when key is up, time.time() when first pressed
    hold_start_h = None
    hold_start_c = None

    # A / D frame-based hold counters
    hold_a = 0
    hold_d = 0

    # Export notification
    export_msg        = ""
    export_msg_frames = 0

    while True:
        dt        = renderer.get_dt()           # seconds since last frame
        speed_lbl = f"{SPEED_LEVELS[speed_idx]}x"

        if export_msg_frames > 0:
            export_msg_frames -= 1
        else:
            export_msg = ""

        # ── Events ──────────────────────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            # ── Mouse button down ────────────────────────────────────────────
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos

                if mx < SIM_PANEL_SIZE:
                    # Sim panel — place a particle at the clicked LJ position
                    lj_x = mx / SCALE
                    lj_y = (SIM_PANEL_SIZE - my) / SCALE
                    sim.add_particle_at(np.array([lj_x, lj_y]))
                    renderer.clear_trails()
                    active_field   = None
                    dragging_slider = False

                else:
                    # HUD panel — convert to HUD-local coordinates
                    hx = mx - SIM_PANEL_SIZE - 1
                    hy = my

                    # Check slider first
                    slider_hit = False
                    for sname, srect in renderer.slider_rects.items():
                        if srect.collidepoint(hx, hy):
                            dragging_slider  = True
                            drag_slider_name = sname
                            slider_hit       = True
                            active_field     = None
                            # Snap to clicked position immediately
                            frac  = max(0.0, min((hx - srect.x) / srect.width, 1.0))
                            new_t = T_SLIDER_MIN + frac * (T_SLIDER_MAX - T_SLIDER_MIN)
                            sim.set_target_temperature(new_t)
                            break

                    if not slider_hit:
                        # Check editable text fields
                        dragging_slider = False
                        field_hit = False
                        for fname, frect in renderer.click_regions.items():
                            if frect.collidepoint(hx, hy):
                                if active_field != fname:
                                    # Pre-fill buffer with current value
                                    if fname == "particles":
                                        edit_buffer = str(sim.state.n)
                                    undo_buffer  = edit_buffer
                                active_field   = fname
                                field_selected = False
                                field_hit      = True
                                break
                        if not field_hit:
                            active_field    = None
                            field_selected  = False

            # ── Mouse button up ──────────────────────────────────────────────
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging_slider = False
                drag_slider_name = None

            # ── Mouse motion ─────────────────────────────────────────────────
            elif event.type == pygame.MOUSEMOTION and dragging_slider:
                mx = event.pos[0]
                hx = mx - SIM_PANEL_SIZE - 1
                if drag_slider_name in renderer.slider_rects:
                    srect = renderer.slider_rects[drag_slider_name]
                    frac  = max(0.0, min((hx - srect.x) / srect.width, 1.0))
                    new_t = T_SLIDER_MIN + frac * (T_SLIDER_MAX - T_SLIDER_MIN)
                    sim.set_target_temperature(new_t)

            # ── Keyboard ─────────────────────────────────────────────────────
            elif event.type == pygame.KEYDOWN:
                k    = event.key
                mods = pygame.key.get_mods()
                ctrl = bool(mods & pygame.KMOD_CTRL)

                # ── Text field is active — route keys to it ──────────────────
                if active_field is not None:
                    if ctrl:
                        # Ctrl+A — select all
                        if k == pygame.K_a:
                            field_selected = True

                        # Ctrl+C — copy buffer to clipboard
                        elif k == pygame.K_c:
                            renderer.set_clipboard(edit_buffer)

                        # Ctrl+X — cut: copy then clear
                        elif k == pygame.K_x:
                            renderer.set_clipboard(edit_buffer)
                            undo_buffer    = edit_buffer
                            edit_buffer    = ""
                            field_selected = False

                        # Ctrl+V — paste from clipboard
                        elif k == pygame.K_v:
                            pasted = _clamp_clipboard_for_field(
                                renderer.get_clipboard(), active_field
                            )
                            if field_selected:
                                undo_buffer  = edit_buffer
                                edit_buffer  = pasted
                                field_selected = False
                            else:
                                edit_buffer += pasted

                        # Ctrl+Z — undo (restore previous buffer)
                        elif k == pygame.K_z:
                            edit_buffer, undo_buffer = undo_buffer, edit_buffer
                            field_selected = False

                    elif k in (pygame.K_RETURN, pygame.K_KP_ENTER):
                        _apply_edit(active_field, edit_buffer, sim)
                        renderer.clear_trails()
                        active_field   = None
                        edit_buffer    = ""
                        field_selected = False

                    elif k == pygame.K_ESCAPE:
                        active_field   = None
                        edit_buffer    = ""
                        field_selected = False

                    elif k == pygame.K_BACKSPACE:
                        if field_selected:
                            undo_buffer    = edit_buffer
                            edit_buffer    = ""
                            field_selected = False
                        else:
                            edit_buffer = edit_buffer[:-1]

                    elif event.unicode:
                        allowed = "0123456789." if active_field == "t_target" else "0123456789"
                        if event.unicode in allowed:
                            if field_selected:
                                undo_buffer    = edit_buffer
                                edit_buffer    = event.unicode
                                field_selected = False
                            else:
                                edit_buffer += event.unicode
                    continue   # swallow all other keys while editing

                # ── Normal key bindings ──────────────────────────────────────
                if k in (pygame.K_q, pygame.K_ESCAPE):
                    pygame.quit(); sys.exit()

                elif k == pygame.K_SPACE:
                    paused = not paused

                elif k == pygame.K_e:
                    sim.toggle_thermostat()

                elif k == pygame.K_v:
                    renderer.toggle_vel_arrows()

                elif k == pygame.K_f:
                    sim.flash_freeze()

                elif k == pygame.K_t:
                    renderer.toggle_trails()

                elif k == pygame.K_r:
                    sim.reset(); renderer.clear_trails()

                elif k == pygame.K_UP:
                    speed_idx = min(speed_idx + 1, len(SPEED_LEVELS) - 1)

                elif k == pygame.K_DOWN:
                    speed_idx = max(speed_idx - 1, 0)

                elif k == pygame.K_l:
                    now_rec = logger.toggle()
                    if not now_rec and logger.record_count > 0:
                        path = _ask_save_path(logger.default_filename())
                        if path:
                            fname = logger.export(path)
                            export_msg        = f"Saved: {fname}"
                            export_msg_frames = EXPORT_MSG_FRAMES
                            print(f"[log] {logger.record_count} rows → {fname}")
                        else:
                            export_msg        = "Export cancelled."
                            export_msg_frames = EXPORT_MSG_FRAMES

                elif k == pygame.K_x:
                    if logger.record_count > 0:
                        path = _ask_save_path(logger.default_filename())
                        if path:
                            fname = logger.export(path)
                            export_msg        = f"Saved: {fname}"
                            export_msg_frames = EXPORT_MSG_FRAMES
                            print(f"[log] {logger.record_count} rows → {fname}")
                        else:
                            export_msg        = "Export cancelled."
                            export_msg_frames = EXPORT_MSG_FRAMES
                    else:
                        export_msg        = "Nothing to export yet."
                        export_msg_frames = EXPORT_MSG_FRAMES

                elif k == pygame.K_1: sim.set_target_temperature(T_SOLID)
                elif k == pygame.K_2: sim.set_target_temperature(T_LIQUID)
                elif k == pygame.K_3: sim.set_target_temperature(T_GAS)

        # ── Held keys ────────────────────────────────────────────────────────
        if active_field is None and not dragging_slider:
            pressed = pygame.key.get_pressed()
            now     = time.time()

            # H / C — time-based quadratic ramp
            if pressed[pygame.K_h]:
                if hold_start_h is None:
                    hold_start_h = now
                sim.set_target_temperature(
                    sim.thermostat.target_temperature
                    + _hold_temp_delta(hold_start_h, dt, +1)
                )
            else:
                hold_start_h = None

            if pressed[pygame.K_c]:
                if hold_start_c is None:
                    hold_start_c = now
                sim.set_target_temperature(
                    sim.thermostat.target_temperature
                    + _hold_temp_delta(hold_start_c, dt, -1)
                )
            else:
                hold_start_c = None

            # A / D — frame-based (rate is less critical here)
            hold_a = hold_a + 1 if pressed[pygame.K_a] else 0
            hold_d = hold_d + 1 if pressed[pygame.K_d] else 0

            if hold_a and hold_a % _add_interval(hold_a) == 0:
                sim.add_particle(); renderer.clear_trails()
            if hold_d and hold_d % _add_interval(hold_d) == 0:
                sim.remove_random_particle(); renderer.clear_trails()

        # ── Physics ──────────────────────────────────────────────────────────
        if not paused:
            for _ in range(SPEED_LEVELS[speed_idx]):
                sim.step()
            step += SPEED_LEVELS[speed_idx]
            logger.record(step, sim.state, sim.potential_energy,
                          sim.thermostat.target_temperature)

        # ── Render ───────────────────────────────────────────────────────────
        renderer.draw_frame(
            state          = sim.state,
            pe             = sim.potential_energy,
            t_target       = sim.thermostat.target_temperature,
            step           = step,
            paused         = paused,
            nve_mode       = not sim.thermostat_enabled,
            speed_lbl      = speed_lbl,
            active_field   = active_field,
            edit_buffer    = edit_buffer,
            field_selected = field_selected,
            log_recording  = logger.is_recording,
            log_count      = logger.record_count,
            export_msg     = export_msg,
        )
        renderer.tick()


if __name__ == "__main__":
    main()
