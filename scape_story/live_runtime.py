"""CPU-only flow control for the interactive server (no model dependencies)."""
import asyncio
import io
import threading

import numpy as np
from PIL import Image


class LatestChunkSender:
    """One socket write plus one replaceable *complete* chunk, across threads.

    Recording happens upstream. Only congestion drops chunks; an uncongested
    client receives every frame. At most one event-loop callback/task is queued,
    even when the event loop itself is blocked. Bytes already in TCP cannot be
    recalled, so a stalled write times out and ends the session.
    """

    def __init__(self, loop, send, on_error, *, timeout=10.0):
        self.loop, self.send, self.on_error = loop, send, on_error
        self.timeout = timeout
        self.lock = threading.Lock()
        self.pending = None
        self.running = False
        self.closed = False
        self.task = None
        self.dropped = 0
        self.sent = 0

    def offer(self, payload):
        with self.lock:
            if self.closed:
                return False
            if self.pending is not None:
                self.dropped += 1
            self.pending = payload
            if not self.running:
                self.running = True
                try:
                    self.loop.call_soon_threadsafe(self._start)
                except RuntimeError:
                    self.closed = True
                    self.pending = None
                    self.running = False
                    raise
        return True

    def _start(self):
        with self.lock:
            if self.closed:
                self.running = False
                return
            self.task = self.loop.create_task(self._pump())

    async def _pump(self):
        try:
            while True:
                with self.lock:
                    if self.closed or self.pending is None:
                        self.running = False
                        self.task = None
                        return
                    payload, self.pending = self.pending, None
                await asyncio.wait_for(self.send(payload), timeout=self.timeout)
                self.sent += 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.close()
            self.on_error(exc)

    def close(self):
        with self.lock:
            self.closed = True
            self.pending = None
            task = self.task
        if task is not None:
            self.loop.call_soon_threadsafe(task.cancel)


class ObservationGate:
    """Skip redundant idle observations, without making story decisions.

    Compare with the last submitted image, so gradual changes accumulate.
    Active lead-ins keep the existing minimum interval. A stable scene still
    gets a heartbeat, and a changed scene/lead-in bypasses visual gating.
    """

    def __init__(self, *, max_silence=12.0, change_threshold=0.035):
        self.max_silence = max_silence
        self.change_threshold = change_threshold
        self.last_image = None
        self.last_phase = None
        self.last_at = None

    @staticmethod
    def signature(jpeg):
        with Image.open(io.BytesIO(jpeg)) as image:
            return np.asarray(image.convert("RGB").resize((32, 18)), dtype=np.float32) / 255.0

    def ready(self, jpeg, story, now, *, user_active=False):
        lead_in = story.get("lead_in")
        phase = (story.get("current_node_id"), repr(lead_in))
        if self.max_silence == 0:
            return True, None, phase
        try:
            signature = self.signature(jpeg)
        except (OSError, ValueError):
            # Preserve provider validation/error reporting for invalid images.
            return True, None, phase
        ready = (
            self.last_at is None or phase != self.last_phase or bool(lead_in) or user_active
            or now - self.last_at >= self.max_silence
            or self.last_image is None
            or float(np.abs(signature - self.last_image).mean()) >= self.change_threshold
        )
        return ready, signature, phase

    def submitted(self, signature, phase, now):
        self.last_image, self.last_phase, self.last_at = signature, phase, now


class BoundedYawCarry:
    """Preserve at most one extra chunk of yaw, for at most three seconds.

    Reversals cancel old debt; focus loss clears it. Per-latent angular limits
    remain the camera integrator's responsibility. Pitch is deliberately not
    carried because it already has a horizon limit and an idle spring.
    """

    def __init__(self, *, lifetime=3.0):
        self.lifetime = lifetime
        self.angle = 0.0
        self.expires = 0.0

    def apply(self, pixels, *, sensitivity, limit, now, reset=False):
        if reset or now >= self.expires:
            self.angle = 0.0
        requested = pixels * sensitivity
        if requested * self.angle < 0:
            self.angle = 0.0
        total = requested + self.angle
        applied = max(-limit, min(limit, total))
        self.angle = max(-limit, min(limit, total - applied))
        if requested:
            self.expires = now + self.lifetime
        return applied / sensitivity if sensitivity else 0.0
