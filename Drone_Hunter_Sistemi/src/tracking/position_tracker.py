"""
Hiperbolik konum takipcisi: min-heap siralama tamponu + konum Kalman filtresi (EKF).

BearingTracker yalnizca ACIYI takip ediyordu; uzaklik yoktu. Bu sinif dogrudan
drone'un yerini (x, y) ve hizini (vx, vy) takip eder:

    durum   x = [px, py, vx, vy]          (metre, metre/sn; korunan alanin koordinatlari)
    hareket sabit hiz + beyaz gurultulu ivme

Olcumler hic donusturulmeden, ham halleriyle filtreye girer:
    * TDOA olayi  : c * dt_i = |p - M_i| - |p - M_1|      (her mikrofon cifti bir hiperbol)
    * yon olayi   : aci = atan2(py - Ky, px - Kx)          (kamera / termal / akustik dizi)
Ikisi de dogrusal olmadigi icin Genisletilmis Kalman (EKF) kullanilir: her
guncellemede olcum fonksiyonu o anki tahmin etrafinda dogrusallastirilir.

Akis (BearingTracker ile ayni):
    olay geldi -> push_*()  : min-heap'e (OLCUM zamanina gore)
    her dongu  -> step(now) : pencereden eski olaylari zaman sirasiyla EKF'ye ver
    cikis      -> estimate(now): konum/hiz "simdi"ye ileri tahmin; uzaklik, yaklasma hizi, ETA
Heap neden sart: akustik TDOA pencereli korelasyonla hesaplandigi icin kameradan
daha gec ulasir; EKF zamani geri saramaz (dt < 0). Tampon sirayi duzeltir.

Guvenilirlik: yon olcumlerinin std'si, verilirse SensorReliabilityModel'den
(ortama gore ogrenilmis) gelir; yoksa sabit tablo. TDOA std'si (saniye) ayri verilir.

Sinirlar: 2B (yukseklik yok; 4. mikrofonla 3B'ye genisletilebilir). Tek hedef:
coklu hedefte her ize bir takipci + olay-iz atamasi gerekir. TDOA ciftleri ortak
referans mikrofonu paylastigi icin hatalari aslinda iliskili; burada bagimsiz sayiliyor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from tracking.bearing_kalman import DEFAULT_MEAS_STD_DEG, measurement_std
from tracking.hyperbolic import C_SOUND, fuse_locate, wrap_rad
from tracking.reorder_buffer import EventReorderBuffer

# Ki-kare kapisi (~%99.7) serbestlik derecesine gore
_GATE = {1: 9.0, 2: 11.8, 3: 14.2, 4: 16.3, 5: 18.2}


@dataclass
class TdoaEvent:
    """Bir ses penceresinden cikan varis zamani farklari (mikrofon 1'e gore, saniye)."""
    timestamp: float
    dts: Sequence[float]
    sigma_t: Optional[float] = None       # None -> takipcinin varsayilani
    source: str = "acoustic_tdoa"


@dataclass
class BearingEvent:
    """Bir sensorun drone'u gordugu yon. camera: sensorun konumu (metre)."""
    timestamp: float
    source: str                            # "vision", "thermal", "acoustic" ...
    angle_deg: float                       # korunan alanin x ekseninden, saat yonu tersine
    confidence: float = 1.0


@dataclass
class PositionEstimate:
    position: np.ndarray
    velocity: np.ndarray
    position_cov: np.ndarray
    range_m: float
    range_std_m: float
    bearing_deg: float
    closing_speed_mps: float              # + yaklasiyor
    eta_s: Optional[float]                # koruma yaricapina varis suresi; None: yaklasmiyor
    confirmed: bool
    hits: int
    sources: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "x_m": round(float(self.position[0]), 2), "y_m": round(float(self.position[1]), 2),
            "vx_mps": round(float(self.velocity[0]), 2), "vy_mps": round(float(self.velocity[1]), 2),
            "range_m": round(self.range_m, 2), "range_std_m": round(self.range_std_m, 2),
            "bearing_deg": round(self.bearing_deg, 2),
            "closing_speed_mps": round(self.closing_speed_mps, 2),
            "eta_s": None if self.eta_s is None else round(self.eta_s, 2),
            "confirmed": self.confirmed, "hits": self.hits, "sources": list(self.sources),
        }


class PositionTracker:
    def __init__(
        self,
        mics: Sequence[Sequence[float]],
        sensor_positions: Optional[Mapping[str, Sequence[float]]] = None,
        protect_center: Sequence[float] = (0.0, 0.0),
        protect_radius_m: float = 0.0,
        window_s: float = 0.25,
        sigma_t: float = 1e-4,
        meas_std_deg: Optional[Dict[str, float]] = None,
        accel_noise: float = 4.0,
        init_speed_std: float = 15.0,
        min_hits: int = 3,
        max_coast_s: float = 3.0,
        max_consecutive_rejects: int = 6,
        c: float = C_SOUND,
        reliability=None,
    ) -> None:
        """
        mics: mikrofon konumlari (metre), ilki referans. En az 3 (2B konum icin).
        sensor_positions: yon olcen sensorlerin konumu, kaynak adina gore
            (ornek {"vision": (0, 0), "thermal": (0, 0)}). Listede olmayan kaynagin yonu kullanilmaz.
        accel_noise: ivme gurultusu yogunlugu (m^2/s^3). Buyuk -> manevraya hizli uyum.
        """
        self.mics = np.asarray(mics, float)
        if self.mics.ndim != 2 or self.mics.shape[1] != 2 or len(self.mics) < 3:
            raise ValueError("2B konum icin en az 3 mikrofon (x, y) gerekli")
        self.sensor_positions = {k: np.asarray(v, float) for k, v in (sensor_positions or {}).items()}
        self.center = np.asarray(protect_center, float)
        self.protect_radius_m = float(protect_radius_m)
        self.buffer = EventReorderBuffer(window_s=window_s)
        self.sigma_t = float(sigma_t)
        self.meas_std_deg = meas_std_deg
        self.q = float(accel_noise)
        self.init_speed_std = float(init_speed_std)
        self.min_hits = int(min_hits)
        self.max_coast_s = float(max_coast_s)
        self.max_consecutive_rejects = int(max_consecutive_rejects)
        self.c = float(c)
        self.reliability = reliability
        self.context: Optional[Dict[str, float]] = None

        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.t: Optional[float] = None
        self.hits = 0
        self.last_update_ts: Optional[float] = None
        self.recent_sources: List[str] = []
        self.rejected = 0
        self._consecutive_rejects = 0
        self._recent_bearings: Dict[str, BearingEvent] = {}

    # -- giris ------------------------------------------------------------
    def set_context(self, context: Optional[Dict[str, float]]) -> None:
        self.context = dict(context) if context else None

    def set_temperature(self, temp_c: float) -> None:
        """Ses hizi sicaklikla degisir; 10 C fark ~%1.8 uzaklik hatasi demektir."""
        self.c = 331.3 + 0.606 * float(temp_c)

    def push_tdoa(self, event: TdoaEvent) -> bool:
        if len(event.dts) != len(self.mics) - 1:
            raise ValueError(f"{len(self.mics) - 1} zaman farki bekleniyordu, {len(event.dts)} geldi")
        key = (event.source, round(float(event.timestamp), 6))
        return self.buffer.push(event.timestamp, event, key=key)

    def push_bearing(self, event) -> bool:
        """BearingEvent ya da projedeki TargetEvent (source, angle_deg, confidence, timestamp)."""
        if getattr(event, "angle_deg", None) is None:
            return False
        if hasattr(event, "target_detected") and not event.target_detected:
            return False
        if event.source not in self.sensor_positions:
            return False
        key = (event.source, round(float(event.timestamp), 6))
        return self.buffer.push(event.timestamp, event, key=key)

    def step(self, now: float) -> int:
        self._drop_if_lost(now)
        n = 0
        for ts, ev in self.buffer.pop_ready(now):
            if isinstance(ev, TdoaEvent):
                self._apply_tdoa(ts, ev)
            else:
                self._apply_bearing(ts, ev)
            n += 1
        return n

    # -- cikis ------------------------------------------------------------
    def estimate(self, now: float) -> Optional[PositionEstimate]:
        self._drop_if_lost(now)
        if self.x is None:
            return None
        x, P = self._predicted(float(now))
        p, v = x[:2], x[2:]
        rel = p - self.center
        rng = float(np.linalg.norm(rel))
        g = rel / max(rng, 1e-9)                         # uzakligin konuma gore turevi
        range_std = float(np.sqrt(max(g @ P[:2, :2] @ g, 0.0)))
        closing = float(-(g @ v))
        eta = None
        if closing > 0.5:
            eta = max(0.0, rng - self.protect_radius_m) / closing
        return PositionEstimate(
            position=p.copy(), velocity=v.copy(), position_cov=P[:2, :2].copy(),
            range_m=rng, range_std_m=range_std, bearing_deg=math.degrees(math.atan2(rel[1], rel[0])),
            closing_speed_mps=closing, eta_s=eta, confirmed=self.hits >= self.min_hits, hits=self.hits,
            sources=sorted(set(self.recent_sources)),
        )

    def report_to(self, queue, target_id: str, now: float, threat_score: float = 1.0) -> Optional[PositionEstimate]:
        """Onayli izi tehdit kuyruguna (ThreatPriorityQueue, varis zamanina gore min-heap) yazar."""
        est = self.estimate(now)
        if est is None or not est.confirmed:
            return est
        queue.update(target_id, now, est.range_m, threat_score, range_source="hyperbolic",
                     closing_speed_mps=est.closing_speed_mps)
        return est

    def reset(self) -> None:
        self.x = self.P = self.t = None
        self.hits = 0
        self.last_update_ts = None
        self.recent_sources = []
        self._consecutive_rejects = 0

    # -- EKF --------------------------------------------------------------
    def _FQ(self, dt: float):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.q
        a, b, cc = dt ** 3 / 3, dt ** 2 / 2, dt
        Q = q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, cc, 0], [0, b, 0, cc]])
        return F, Q

    def _predicted(self, t: float):
        dt = max(0.0, t - self.t)
        F, Q = self._FQ(dt)
        return F @ self.x, F @ self.P @ F.T + Q

    def _predict(self, t: float) -> None:
        if t < self.t:
            raise ValueError(f"Zaman geri gidemez (dt={t - self.t:.4f}s). Olaylari siralayin.")
        self.x, self.P = self._predicted(t)
        self.t = t

    def _update(self, y: np.ndarray, H: np.ndarray, R: np.ndarray) -> bool:
        S = H @ self.P @ H.T + R
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False
        nis = float(y @ Si @ y)
        if nis > _GATE.get(len(y), 3.0 * len(y) + 4):
            return False
        K = self.P @ H.T @ Si
        self.x = self.x + K @ y
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T          # Joseph formu
        return True

    def _tdoa_model(self, p: np.ndarray):
        r = np.maximum(np.linalg.norm(p - self.mics, axis=1), 1e-6)
        h = r[1:] - r[0]
        u = (p - self.mics) / r[:, None]
        H = np.zeros((len(h), 4))
        H[:, :2] = u[1:] - u[0]
        return h, H

    def _bearing_std_rad(self, ev) -> float:
        table = self.meas_std_deg
        if self.reliability is not None and self.context is not None:
            table = {**(self.meas_std_deg or DEFAULT_MEAS_STD_DEG), **self.reliability.std_table(self.context)}
        return math.radians(measurement_std(ev.source, getattr(ev, "confidence", 1.0), table))

    def _apply_tdoa(self, ts: float, ev: TdoaEvent) -> None:
        sig = self.sigma_t if ev.sigma_t is None else float(ev.sigma_t)
        z = self.c * np.asarray(ev.dts, float)
        if self.x is None:
            self._init_from_tdoa(ts, ev, sig)
            return
        self._predict(ts)
        h, H = self._tdoa_model(self.x[:2])
        R = np.eye(len(z)) * (self.c * sig) ** 2
        self._after(self._update(z - h, H, R), ts, ev, lambda: self._init_from_tdoa(ts, ev, sig))

    def _apply_bearing(self, ts: float, ev) -> None:
        self._recent_bearings[ev.source] = ev
        if self.x is None:
            return                                # yon tek basina uzaklik vermez; TDOA bekle
        self._predict(ts)
        K = self.sensor_positions[ev.source]
        d = self.x[:2] - K
        q = max(d @ d, 1e-9)
        y = np.array([wrap_rad(math.radians(ev.angle_deg) - math.atan2(d[1], d[0]))])
        H = np.array([[-d[1] / q, d[0] / q, 0.0, 0.0]])
        R = np.array([[self._bearing_std_rad(ev) ** 2]])
        self._after(self._update(y, H, R), ts, ev, None)

    def _after(self, accepted: bool, ts: float, ev, reinit) -> None:
        if accepted:
            self._accept(ts, ev.source)
            return
        self.rejected += 1
        self._consecutive_rejects += 1
        if self._consecutive_rejects >= self.max_consecutive_rejects and reinit is not None:
            self.reset()
            reinit()

    def _init_from_tdoa(self, ts: float, ev: TdoaEvent, sig: float) -> None:
        cams, angs = [], []
        for src, b in self._recent_bearings.items():  # yakin zamanli yonler baslangici saglamlastirir
            if abs(b.timestamp - ts) < 0.5:
                cams.append(self.sensor_positions[src])
                angs.append(math.radians(b.angle_deg))
        p, cov = fuse_locate(self.mics, np.asarray(ev.dts, float), sigma_t=sig, cams=cams, angles=angs,
                             sigma_ang=math.radians(2.0), c=self.c)
        if not np.all(np.isfinite(p)) or not np.all(np.isfinite(cov)):
            return
        cov = cov + np.eye(2) * 1.0                   # sayisal taban
        self.x = np.array([p[0], p[1], 0.0, 0.0])
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = cov
        self.P[2, 2] = self.P[3, 3] = self.init_speed_std ** 2
        self.t = ts
        self._accept(ts, ev.source)

    def _accept(self, ts: float, source: str) -> None:
        self.hits += 1
        self.last_update_ts = ts
        self._consecutive_rejects = 0
        self.recent_sources = (self.recent_sources + [source])[-10:]

    def _drop_if_lost(self, now: float) -> None:
        if self.x is not None and self.last_update_ts is not None and float(now) - self.last_update_ts > self.max_coast_s:
            self.reset()
