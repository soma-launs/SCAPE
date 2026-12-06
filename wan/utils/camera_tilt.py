"""How far a still image's camera looks up or down from level.

The world model takes poses relative to the image's own camera, so a picture
shot looking 16 degrees up has its true vertical 16 degrees off the camera's
up axis. FPSCameraIntegrator needs that tilt (base_pitch): with it, yaw turns
about the world's vertical and walking follows the ground. Without it a 70
degree turn on the lake demo rolled the horizon by ~13 degrees, and walking
went along the optical axis (2026-10-04, docs/DEPLOYMENT.md section 22).

The estimate comes from GeoCalib (cvg/GeoCalib, ECCV 2024, Apache-2.0), an
optional dependency: on the pods it lives in vendor/geocalib on the volume
(scripts/runpod_runtime_env.sh). Without it every image counts as level.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

log = logging.getLogger(__name__)

# An estimate is used only when GeoCalib is this sure; fantasy or abstract
# pictures (a dragon rider's view, a foggy pastel room) came back with 6-11
# degrees of uncertainty and are treated as level.
MAX_UNCERTAINTY_DEG = 6.0
# Below this the tilt is within the estimator's noise for level pictures.
MIN_PITCH_DEG = 2.0
MAX_PITCH_DEG = 25.0


def usable_pitch(pitch_deg: float, uncertainty_deg: float) -> float:
    """The base pitch to apply for one estimate; 0.0 when it is not trusted."""
    if not (math.isfinite(pitch_deg) and math.isfinite(uncertainty_deg)):
        return 0.0
    if uncertainty_deg > MAX_UNCERTAINTY_DEG or abs(pitch_deg) < MIN_PITCH_DEG:
        return 0.0
    return max(-MAX_PITCH_DEG, min(MAX_PITCH_DEG, pitch_deg))


class CameraTiltEstimator:
    """GeoCalib behind the one question the server asks.

    weights_dir is a torch.hub directory holding geocalib/pinhole.tar (so a
    pod does not download at session time); None uses the default hub cache.
    """

    def __init__(self, device, weights_dir: str | os.PathLike | None = None):
        import torch
        from geocalib import GeoCalib

        hub = torch.hub.get_dir()
        if weights_dir is not None:
            torch.hub.set_dir(str(weights_dir))
        try:
            self.model = GeoCalib().to(device).eval()
        finally:
            torch.hub.set_dir(hub)
        self.device = device
        self._cache: dict[tuple[str, float, int], tuple[float, float]] = {}

    def estimate(self, image, focal_px: float) -> tuple[float, float]:
        """(pitch, uncertainty) in degrees for an RGB PIL image as the model
        sees it. focal_px is the world model's focal length for that image
        size: the tilt has to be the one its intrinsics imply, not the one of
        whatever lens GeoCalib would guess."""
        import numpy as np
        import torch

        pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)
        pixels = pixels.float().div(255).to(self.device)
        with torch.no_grad():
            result = self.model.calibrate(
                pixels, priors={"focal": torch.tensor(float(focal_px), device=self.device)})
        pitch = math.degrees(float(result["gravity"].rp.flatten()[1]))
        uncertainty = math.degrees(float(result["pitch_uncertainty"].flatten()[0]))
        return pitch, uncertainty

    def base_pitch(self, path, focal_px: float, size: tuple[int, int]) -> dict:
        """Estimate for the image file at `path`, center-cropped to `size`
        (width, height) like the session's inputs. Cached per file."""
        from PIL import Image, ImageOps

        path = Path(path)
        key = (str(path), round(float(focal_px), 1), path.stat().st_mtime_ns)
        if key not in self._cache:
            with Image.open(path) as source:
                image = ImageOps.fit(source.convert("RGB"), size,
                                     method=Image.Resampling.BICUBIC, centering=(0.5, 0.5))
            self._cache[key] = self.estimate(image, focal_px)
        pitch, uncertainty = self._cache[key]
        return {"pitch_deg": round(pitch, 2), "uncertainty_deg": round(uncertainty, 2),
                "base_pitch_deg": round(usable_pitch(pitch, uncertainty), 2)}


def load_estimator(device):
    """The estimator, or None when LINGBOT_CAMERA_TILT=0 or GeoCalib is not
    installed (every image then counts as level, as before)."""
    if os.environ.get("LINGBOT_CAMERA_TILT", "auto") == "0":
        return None
    try:
        return CameraTiltEstimator(device, os.environ.get("LINGBOT_GEOCALIB_WEIGHTS") or None)
    except ImportError as exc:
        log.info("camera tilt estimation off (GeoCalib not installed: %s)", exc)
    except Exception:  # noqa: BLE001 - a missing optional model must not stop the server
        log.exception("camera tilt estimation off (GeoCalib failed to load)")
    return None
