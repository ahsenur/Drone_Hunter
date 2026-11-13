"""
Yon (bearing) icin Kalman filtresi.

Neden yon? Sistemdeki olcumler (kamera, termal, akustik TDOA) hedefin
konumunu degil ACISINI veriyor; radar simulasyonu ise artik aci tasimiyor.
Bu yuzden durum vektoru aci ve acisal hizdir:

    x = [theta (derece), omega (derece/sn)]

Hareket modeli: sabit acisal hiz + beyaz gurultulu ivme (CV modeli).
Her sensorun olcumu ayri ayri, siralı guncelleme ile islenir. Bu, eski
"agirlikli aci ortalamasi"nin yerini alir: hangi sensore ne kadar
guvenilecegi elle yazilmis agirlikla degil, olcum gurultusu (R) ve
filtrenin kendi belirsizligi (P) ile belirlenir.

R su an varsayimsal sabitlerdir (DEFAULT_MEAS_STD_DEG). Sensor guvenilirligini
ortama gore ogrenen model yapildiginda dogal baglanti noktasi burasidir:
model, o anki kosul icin sensor basina std (ya da carpan) uretir ve
`update(..., std_deg=...)` ile verilir.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# Varsayimsal olcum standart sapmalari (derece). OLCULMUS DEGILDIR.
DEFAULT_MEAS_STD_DEG = {
    "vision": 2.0,
    "thermal": 3.0,
    "acoustic": 8.0,
    "radar": 5.0,
}


def wrap_deg(angle: float) -> float:
    """[-180, 180) araligina sarar. 359 -> 1 farki +2 derece olsun diye gerekli."""
    return (float(angle) + 180.0) % 360.0 - 180.0


@dataclass
class UpdateResult:
    accepted: bool
    innovation_deg: float
    nis: float           # normalize innovation kare (y^2/S); kapi testi bununla yapilir


class BearingKalmanFilter:
    def __init__(
        self,
        angle_deg: float,
        timestamp: float,
        angle_std_deg: float = 5.0,
        rate_std_deg_s: float = 30.0,
        accel_noise: float = 50.0,
        gate_nis: float = 9.0,
    ) -> None:
        """
        accel_noise: acisal ivme gurultusunun spektral yogunlugu (deg^2/s^3).
            Buyuk -> manevraya hizli uyum, daha gurultulu cikis.
        gate_nis: 1 serbestlik dereceli ki-kare kapisi. 9.0 ~ 3 sigma.
            Kapiyi asan olcum aykiri sayilir ve kullanilmaz.
        """
        self.x = np.array([float(angle_deg) % 360.0, 0.0])
        self.P = np.diag([angle_std_deg ** 2, rate_std_deg_s ** 2])
        self.t = float(timestamp)
        self.q = float(accel_noise)
        self.gate_nis = float(gate_nis)

    # -- tahmin -----------------------------------------------------------
    def _transition(self, dt: float):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.q
        Q = q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0], [dt ** 2 / 2.0, dt]])
        return F, Q

    def predict(self, timestamp: float) -> None:
        dt = float(timestamp) - self.t
        if dt < 0:
            # Siralama tamponu varken buraya dusulmemeli.
            raise ValueError(f"Zaman geri gidemez (dt={dt:.4f}s). Olaylari siralayin.")
        if dt == 0:
            return
        F, Q = self._transition(dt)
        self.x = F @ self.x
        self.x[0] %= 360.0
        self.P = F @ self.P @ F.T + Q
        self.t = float(timestamp)

    def predicted(self, timestamp: float):
        """Durumu degistirmeden ileri tahmin: (aci, hiz, aci_std)."""
        dt = max(0.0, float(timestamp) - self.t)
        F, Q = self._transition(dt)
        x = F @ self.x
        P = F @ self.P @ F.T + Q
        return float(x[0] % 360.0), float(x[1]), float(np.sqrt(P[0, 0]))

    # -- guncelleme -------------------------------------------------------
    def update(self, angle_deg: float, std_deg: float) -> UpdateResult:
        H = np.array([[1.0, 0.0]])
        R = float(std_deg) ** 2
        y = wrap_deg(float(angle_deg) - self.x[0])
        S = float(self.P[0, 0]) + R          # H P H^T, H = [1, 0]
        nis = y * y / S
        if nis > self.gate_nis:
            return UpdateResult(False, y, nis)
        K = (self.P @ H.T / S).ravel()
        self.x = self.x + K * y
        self.x[0] %= 360.0
        # Joseph formu: sayisal olarak simetrik/pozitif kalir
        I_KH = np.eye(2) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * R
        return UpdateResult(True, y, nis)

    @property
    def angle_deg(self) -> float:
        return float(self.x[0])

    @property
    def rate_deg_s(self) -> float:
        return float(self.x[1])

    @property
    def angle_std_deg(self) -> float:
        return float(np.sqrt(self.P[0, 0]))


def measurement_std(source: str, confidence: float, table=None, floor_conf: float = 0.1) -> float:
    """Kaynak std'si, dusuk guvenli tespitte buyutulur: std / sqrt(guven)."""
    table = table or DEFAULT_MEAS_STD_DEG
    base = float(table.get(source, 10.0))
    conf = max(float(confidence), floor_conf)
    return base / np.sqrt(conf)
