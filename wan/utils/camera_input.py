"""Live WASD + mouse -> camera-to-world poses for the interactive session.

The offline path reads a whole poses.npy (OpenCV convention, per-latent-frame
c2w). For live play the WebRTC server drives the model chunk-by-chunk, so it
needs to SYNTHESISE poses from held keys + mouse deltas, one per latent frame,
continuously. This is the analog of SANA-WM's camera_control.CameraPoseIntegrator
(which lives in the NVlabs/Sana upstream and is not vendored here) — a minimal
FPS integrator that emits OpenCV c2w matrices, plus the framewise-relative
conversion the DiT's Plücker conditioning expects.

Mouse deltas arrive in bursts because generation drains input only once per
chunk. Sensitivity and per-latent-frame angular limits therefore keep a fast
mouse gesture from becoming one large camera jump. Pitch is intentionally
shallow and springs back toward level when vertical input stops: otherwise an
accumulated pitch turns later world-up yaw into a relative transform with a
large view-axis component, which the model can render as horizon roll.
"""
import math

import numpy as np

# FPS profile: mouse owns yaw/pitch, keys drive translation only. Mirrors the
# SANA adapter (scape-experiment/sana-wm/mouse_kbd_adapter.py).
KEY_TO_CONTROL = {"w": "forward", "s": "back", "a": "strafe_left", "d": "strafe_right"}
# Offline inference normalizes framewise translation so each clip's max is
# exactly 1.0 (cam_utils.compute_relative_poses); example/03 has median 0.193
# after that. 0.25 drove the model in its weak-response regime and the client
# plays back ~2.9x slow-motion at 2.2 s/chunk, so perceived speed is a third
# of that again. 0.5 = half the model's motion range; slider ceiling stays 1.0.
DEFAULT_TRANSLATION_SPEED = 0.5    # world units per latent frame (calibrate)
DEFAULT_MOUSE_SENS_DEG = 0.04      # yaw/pitch degrees per mouse pixel
MAX_YAW_STEP_DEG = 4.0             # discard burst excess; avoid horizon roll
MAX_PITCH_STEP_DEG = 1.5
# Mouse look is yaw only: both pitch limits are 0. The model has no absolute
# orientation, so whatever tilt a pitch leaves in the picture stays, and the
# player cannot undo it. On the lake demo (H100, 2026-10-04,
# docs/DEPLOYMENT.md section 20): 10 up / 20 down with a 2x down gain left the
# horizon at the top edge and the scene collapsed; +-10 kept a tilted
# horizon; +-5 held on vertical-only input but diagonal mouse sweeps (how a
# hand moves) left a ~15 degree roll; the same sweeps without pitch stayed
# level. Raise the limits to bring pitch back; the machinery below stays.
PITCH_LIMIT_DEG = 0.0              # looking up
PITCH_LIMIT_DOWN_DEG = 0.0
PITCH_DOWN_GAIN = 1.0
# Latent frames the pitch stays level after the picture starts from a single
# image (session start, anchor reset): one local attention window. With only
# that image in memory even +-2.5 degrees sent the view into the sky for
# good; the same input one window later tilted and came back.
PITCH_SETTLE_LATENT_FRAMES = 18
PITCH_DEADZONE_PX = 0.5
PITCH_RECENTER = 0.70               # retained pitch per idle latent frame
PITCH_SNAP_DEG = 0.05
# Input is drained once per ~2.2 s chunk, so a low-pass here only weakens the
# first chunk of every press (0.5 averaged ~0.7x speed); 1.0 = snap to target.
VEL_SMOOTH = 1.0


def _rot(yaw, pitch):
    """OpenCV camera rotation (x-right, y-down, z-forward): yaw about world up,
    pitch about camera right. Signs are part of the calibration surface."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], np.float32)
    r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], np.float32)
    return r_yaw @ r_pitch


def _clamp(value, limit):
    return max(-limit, min(limit, value))


class FPSCameraIntegrator:
    """Stateful WASD+mouse -> OpenCV c2w. One instance per session; call step()
    once per latent frame. Starts at identity (the start frame's pose)."""

    def __init__(self, translation_speed=DEFAULT_TRANSLATION_SPEED,
                 mouse_sens_deg=DEFAULT_MOUSE_SENS_DEG,
                 pitch_limit_deg=PITCH_LIMIT_DEG,
                 pitch_limit_down_deg=PITCH_LIMIT_DOWN_DEG,
                 pitch_down_gain=PITCH_DOWN_GAIN,
                 max_yaw_step_deg=MAX_YAW_STEP_DEG,
                 max_pitch_step_deg=MAX_PITCH_STEP_DEG,
                 pitch_deadzone_px=PITCH_DEADZONE_PX,
                 pitch_recenter=PITCH_RECENTER,
                 pitch_snap_deg=PITCH_SNAP_DEG,
                 pitch_settle_frames=PITCH_SETTLE_LATENT_FRAMES,
                 base_pitch_deg=0.0,
                 invert_yaw=False, invert_pitch=True):
        self.tspeed = translation_speed
        self.msens = math.radians(mouse_sens_deg)
        self.pitch_limit = math.radians(pitch_limit_deg)
        self.pitch_limit_down = math.radians(pitch_limit_down_deg)
        self.pitch_down_gain = pitch_down_gain
        self.max_yaw_step = math.radians(max_yaw_step_deg)
        self.max_pitch_step = math.radians(max_pitch_step_deg)
        self.pitch_deadzone_px = pitch_deadzone_px
        self.pitch_recenter = pitch_recenter
        self.pitch_snap = math.radians(pitch_snap_deg)
        self.pitch_settle_frames = pitch_settle_frames
        # How far the picture's own camera looks up (+) or down (-) from
        # level. Yaw turns about the world's vertical and walking follows the
        # ground, so this tilt has to be in the pose: with 0 for a picture
        # shot looking up 13.5 degrees, a 70 degree turn rolled the horizon by
        # the 13 degrees geometry predicts.
        self.base_pitch = math.radians(base_pitch_deg)
        self.pitch_hold = pitch_settle_frames   # frames left with pitch level
        self.syaw = -1.0 if invert_yaw else 1.0
        self.spitch = -1.0 if invert_pitch else 1.0
        self.pos = np.zeros(3, np.float32)
        self.yaw = 0.0
        self.pitch = 0.0
        self.vel = np.zeros(3, np.float32)   # smoothed camera-local translation

    def step(self, keys, mdx=0.0, mdy=0.0):
        """Advance one latent frame. keys: iterable of held w/a/s/d. mdx/mdy:
        accumulated mouse pixel deltas for this frame. Returns c2w [4,4]."""
        controls = {KEY_TO_CONTROL[k] for k in keys if k in KEY_TO_CONTROL}
        tgt = np.zeros(3, np.float32)   # camera-local: +x right, +z forward
        if "forward" in controls:       tgt[2] += self.tspeed
        if "back" in controls:          tgt[2] -= self.tspeed
        if "strafe_right" in controls:  tgt[0] += self.tspeed
        if "strafe_left" in controls:   tgt[0] -= self.tspeed
        self.vel += (tgt - self.vel) * VEL_SMOOTH

        # A chunk can accumulate hundreds of mouse pixels while the GPU is
        # generating. Bound the rotation presented to one latent frame instead
        # of asking the world model to explain a discontinuous camera jump.
        yaw_step = _clamp(self.syaw * mdx * self.msens, self.max_yaw_step)
        self.yaw += yaw_step
        if self.pitch_hold > 0:
            self.pitch_hold -= 1
            mdy = 0.0
        if abs(mdy) > self.pitch_deadzone_px:
            raw = self.spitch * mdy * self.msens
            # Negative pitch looks down (OpenCV y-down, see _rot).
            if raw < 0:
                raw *= self.pitch_down_gain
            pitch_step = _clamp(raw, self.max_pitch_step * (
                self.pitch_down_gain if raw < 0 else 1.0))
            self.pitch += pitch_step
        else:
            # The idle spring is camera motion too: at the 10-degree limit,
            # multiplying by 0.70 would jump 3 degrees in one latent frame,
            # twice the limit applied to mouse input above.
            pitch_step = _clamp(
                self.pitch * (self.pitch_recenter - 1.0),
                self.max_pitch_step,
            )
            self.pitch += pitch_step
            if abs(self.pitch) < self.pitch_snap:
                self.pitch = 0.0
        self.pitch = max(-self.pitch_limit_down, min(self.pitch_limit, self.pitch))

        rot = _rot(self.yaw, self.base_pitch + self.pitch)
        # Walk on the ground plane along the heading, as FPS controls do: with
        # pitch in the step, holding W while looking down (up to 20 deg) sank
        # the camera by a third of its speed and the view dove into the floor.
        self.pos += _rot(self.yaw, 0.0) @ self.vel

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = rot
        c2w[:3, 3] = self.pos
        return c2w

    def level(self, base_pitch_deg=None):
        """Drop the held pitch because the picture was replaced by a level
        image (a scene's key image at an anchor reset), and hold the pitch
        level for pitch_settle_frames like a new session. Returns the
        levelled pose. The server passes no anchor for the reset chunk
        instead (framewise_relative then gives its first frame the identity,
        as at session start).

        Poses reach the model as frame-to-frame deltas, so the pitch is the
        only absolute state: left as it was, its spring back to level and its
        limits would tilt a picture that never had that tilt (2026-10-04: a
        reset while looking up left the view on the water for good).
        """
        self.pitch = 0.0
        self.pitch_hold = self.pitch_settle_frames
        if base_pitch_deg is not None:   # the new picture's own tilt
            self.base_pitch = math.radians(base_pitch_deg)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = _rot(self.yaw, self.base_pitch)
        c2w[:3, 3] = self.pos
        return c2w


def framewise_relative(c2ws_abs, prev_anchor=None):
    """Absolute c2w chunk [n,4,4] -> framewise (i-1 -> i) relative poses the
    Plücker conditioning wants, matching the offline compute_relative_poses(
    framewise=True) shape (frame 0 relative to prev_anchor, or identity if None).

    Unlike the offline path we do NOT re-normalise translations by a per-array
    max (that scale is unknowable mid-stream); the integrator's translation_speed
    IS the motion scale. Returns a torch-free np array [n,4,4] float32.
    """
    anchor = c2ws_abs[0] if prev_anchor is None else prev_anchor
    seq = np.concatenate([anchor[None], c2ws_abs], axis=0)  # [n+1,4,4]
    out = np.zeros((len(c2ws_abs), 4, 4), np.float32)
    for i in range(len(c2ws_abs)):
        a, b = seq[i], seq[i + 1]
        r_a = a[:3, :3]
        rel = np.eye(4, dtype=np.float32)
        rel[:3, :3] = r_a.T @ b[:3, :3]
        rel[:3, 3] = r_a.T @ (b[:3, 3] - a[:3, 3])
        out[i] = rel
    out[0] = np.eye(4, dtype=np.float32) if prev_anchor is None else out[0]
    return out


def demo():
    """assert-based self-check: shapes, identity start, forward motion sign."""
    integ = FPSCameraIntegrator()
    poses = np.stack([integ.step(set(), 0.0, 0.0) for _ in range(4)])
    assert poses.shape == (4, 4, 4)
    assert np.allclose(poses[0], np.eye(4), atol=1e-5), "still start != identity"
    integ = FPSCameraIntegrator()
    fwd = np.stack([integ.step({"w"}, 0.0, 0.0) for _ in range(8)])
    assert fwd[-1, 2, 3] > fwd[0, 2, 3], "held 'w' should advance +z (forward)"
    rel = framewise_relative(fwd)
    assert rel.shape == (8, 4, 4)
    assert np.allclose(rel[0], np.eye(4), atol=1e-5), "frame 0 rel != identity"
    print("camera_input demo OK")


if __name__ == "__main__":
    demo()
