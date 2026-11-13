"""
Siralama tamponu + Kalman filtresini birlestiren tek hedefli iz takipcisi.

Akis:
    olay geldi  -> push()      : min-heap'e (olcum zamanina gore)
    her dongu   -> step(now)   : pencereyi gecmis olaylari sirayla Kalman'a ver
    cikis       -> estimate(now): izi "simdi"ye ileri tahmin et

Veri iliskilendirme yok: mevcut fuzyon gibi, aktif her olay tek hedefe ait
sayilir. Coklu hedef icin ileride her ize bir BearingTracker + atama
(en yakin komsu / Hungarian) eklenebilir.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from tracking.bearing_kalman import DEFAULT_MEAS_STD_DEG, BearingKalmanFilter, measurement_std
from tracking.reorder_buffer import EventReorderBuffer


@dataclass
class TrackEstimate:
    angle_deg: float
    rate_deg_s: float
    angle_std_deg: float
    confirmed: bool
    hits: int
    age_since_update_s: float
    sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "angle_deg": round(self.angle_deg, 2),
            "rate_deg_s": round(self.rate_deg_s, 2),
            "angle_std_deg": round(self.angle_std_deg, 2),
            "confirmed": self.confirmed,
            "hits": self.hits,
            "age_since_update_s": round(self.age_since_update_s, 3),
            "sources": list(self.sources),
        }


class BearingTracker:
    def __init__(
        self,
        window_s: float = 0.15,
        meas_std_deg: Optional[Dict[str, float]] = None,
        accel_noise: float = 50.0,
        gate_nis: float = 9.0,
        min_hits: int = 3,
        max_coast_s: float = 2.0,
        max_consecutive_rejects: int = 5,
        reliability=None,
    ) -> None:
        self.buffer = EventReorderBuffer(window_s=window_s)
        self.meas_std_deg = meas_std_deg
        self.accel_noise = accel_noise
        self.gate_nis = gate_nis
        self.min_hits = min_hits
        self.max_coast_s = max_coast_s
        self.max_consecutive_rejects = max_consecutive_rejects
        # Opsiyonel: ortama gore R ogrenen model (tracking/reliability.py). Baglam
        # (sis, gurultu ...) set_context ile verilir; yoksa sabit tablo kullanilir.
        self.reliability = reliability
        self.context: Optional[Dict[str, float]] = None

        self.kf: Optional[BearingKalmanFilter] = None
        self.hits = 0
        self.last_update_ts: Optional[float] = None
        self.recent_sources: List[str] = []
        self.rejected = 0
        self._consecutive_rejects = 0

    # -- giris ------------------------------------------------------------
    def set_context(self, context: Optional[Dict[str, float]]) -> None:
        """Ortam ozellikleri. Olay islenirken GUNCEL baglam kullanilir (yavas degistigi varsayilir)."""
        self.context = dict(context) if context else None

    def push(self, event) -> bool:
        """TargetEvent (ya da ayni alanlara sahip nesne) ekler."""
        if event is None or not getattr(event, "target_detected", False):
            return False
        if getattr(event, "angle_deg", None) is None:
            return False
        key = (event.source, round(float(event.timestamp), 6))
        return self.buffer.push(event.timestamp, event, key=key)

    def step(self, now: float) -> int:
        """Hazir olaylari isler. Islenen olay sayisini doner."""
        self._drop_if_lost(now)
        processed = 0
        for ts, event in self.buffer.pop_ready(now):
            self._apply(ts, event)
            processed += 1
        return processed

    # -- cikis ------------------------------------------------------------
    def estimate(self, now: float) -> Optional[TrackEstimate]:
        self._drop_if_lost(now)
        if self.kf is None:
            return None
        angle, rate, std = self.kf.predicted(now)
        return TrackEstimate(
            angle_deg=angle,
            rate_deg_s=rate,
            angle_std_deg=std,
            confirmed=self.hits >= self.min_hits,
            hits=self.hits,
            age_since_update_s=max(0.0, float(now) - (self.last_update_ts or now)),
            sources=sorted(set(self.recent_sources)),
        )

    def reset(self) -> None:
        self.kf = None
        self.hits = 0
        self.last_update_ts = None
        self.recent_sources = []
        self._consecutive_rejects = 0

    # -- ic ---------------------------------------------------------------
    def _drop_if_lost(self, now: float) -> None:
        if self.kf is not None and self.last_update_ts is not None:
            if float(now) - self.last_update_ts > self.max_coast_s:
                self.reset()

    def _apply(self, ts: float, event) -> None:
        table = self.meas_std_deg
        if self.reliability is not None and self.context is not None:
            learned = self.reliability.std_table(self.context)
            table = {**(self.meas_std_deg or DEFAULT_MEAS_STD_DEG), **learned}
        std = measurement_std(event.source, event.confidence, table)
        if self.kf is None:
            self.kf = BearingKalmanFilter(
                angle_deg=event.angle_deg, timestamp=ts, angle_std_deg=std,
                accel_noise=self.accel_noise, gate_nis=self.gate_nis,
            )
            self._accept(ts, event.source)
            return
        self.kf.predict(ts)
        result = self.kf.update(event.angle_deg, std)
        if result.accepted:
            self._accept(ts, event.source)
        else:
            self.rejected += 1
            self._consecutive_rejects += 1
            # Ust uste reddediliyorsa iz muhtemelen yanlis; olcumden yeniden basla.
            if self._consecutive_rejects >= self.max_consecutive_rejects:
                self.reset()
                self.kf = BearingKalmanFilter(
                    angle_deg=event.angle_deg, timestamp=ts, angle_std_deg=std,
                    accel_noise=self.accel_noise, gate_nis=self.gate_nis,
                )
                self._accept(ts, event.source)

    def _accept(self, ts: float, source: str) -> None:
        self.hits += 1
        self.last_update_ts = ts
        self._consecutive_rejects = 0
        self.recent_sources = (self.recent_sources + [source])[-10:]
