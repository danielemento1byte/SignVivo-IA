"""Two-hand motion segmentation with explicit hysteresis.

Only wrist trajectories from the two MediaPipe hands are used. Thresholds are
provisional and must be evaluated on consented LSP recordings before default use.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np


@dataclass(frozen=True)
class SegmentedSequence:
    frames: np.ndarray
    reason: str


class MotionSegmenter:
    def __init__(self, start_speed=1.8, stop_speed=.55, start_frames=2,
                 stop_frames=8, min_frames=10, max_frames=180, lost_frames=10):
        if not (np.isfinite(start_speed) and np.isfinite(stop_speed) and
                0 <= stop_speed < start_speed):
            raise ValueError('Se requiere 0 <= stop_speed < start_speed.')
        if min(start_frames, stop_frames, min_frames, max_frames, lost_frames) < 1 or min_frames > max_frames:
            raise ValueError('Los limites de cuadros deben ser positivos y min_frames <= max_frames.')
        self.start_speed=float(start_speed)
        self.stop_speed=float(stop_speed)
        self.start_frames=int(start_frames)
        self.stop_frames=int(stop_frames)
        self.min_frames=int(min_frames)
        self.max_frames=int(max_frames)
        self.lost_frames=int(lost_frames)
        self.reset()

    def reset(self):
        self._previous=np.full((2,2),np.nan,np.float32)
        self._previous_scale=np.full(2,np.nan,np.float32)
        self._previous_time=None
        self._pending=[]
        self._frames=[]
        self._below_stop=0
        self._lost=0

    @property
    def recording(self):
        return bool(self._frames)

    @property
    def frame_count(self):
        return len(self._frames) if self._frames else len(self._pending)

    def _energy(self, raw, now):
        wrist=raw[:,0,:2]
        middle=raw[:,9,:2]
        valid=np.isfinite(wrist).all(axis=1) & np.isfinite(middle).all(axis=1)
        scale=np.linalg.norm(middle-wrist,axis=1)
        valid &= np.isfinite(scale) & (scale > .025)
        dt=None if self._previous_time is None else now-self._previous_time
        speeds=[]
        if dt is not None and dt > 0:
            for side in range(2):
                if valid[side] and np.isfinite(self._previous[side]).all():
                    distance=float(np.linalg.norm(wrist[side]-self._previous[side]))
                    palm=float((scale[side]+self._previous_scale[side])*.5)
                    speeds.append(distance/max(palm,1e-6)/dt)
        self._previous[:]=np.nan
        self._previous_scale[:]=np.nan
        self._previous[valid]=wrist[valid]
        self._previous_scale[valid]=scale[valid]
        self._previous_time=now
        return max(speeds) if speeds else None

    def update(self, raw, timestamp=None):
        a=np.asarray(raw,dtype=np.float32)
        if a.shape != (2,21,3):
            raise ValueError('Se esperan landmarks raw[2,21,3].')
        now=time.monotonic() if timestamp is None else float(timestamp)
        if not np.isfinite(now):
            raise ValueError('timestamp debe ser finito.')
        energy=self._energy(a,now)
        sample=a.copy()

        if not self._frames:
            if energy is not None and energy >= self.start_speed:
                self._pending.append(sample)
                if len(self._pending) >= self.start_frames:
                    self._frames=self._pending
                    self._pending=[]
                    self._below_stop=0
                    self._lost=0
            else:
                self._pending.clear()
            return None

        self._frames.append(sample)
        if len(self._frames) >= self.max_frames:
            return self._finish('max_length')
        # A short gap is tracking loss; a long one means the hands left the frame.
        self._lost = 0 if np.isfinite(a[:,0,:2]).all(axis=1).any() else self._lost+1
        if self._lost >= self.lost_frames:
            del self._frames[-self._lost:]
            return self._finish('hands_gone')
        if energy is not None:
            self._below_stop = self._below_stop+1 if energy < self.stop_speed else 0
        if self._below_stop >= self.stop_frames:
            return self._finish('stillness')
        return None

    def _finish(self, reason):
        if not self._frames:
            return None
        frames=np.stack(self._frames).astype(np.float32,copy=False)
        self._frames=[]
        self._pending=[]
        self._below_stop=0
        self._lost=0
        return SegmentedSequence(frames=frames,reason=reason) if len(frames)>=self.min_frames else None
