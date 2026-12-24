"""
Pasif hiperbolik konumlama cekirdegi (TDOA hiperbolleri + kamera/termal yonleri).

    |P - M_i| - |P - M_1| = c * dt_i      -> odaklari M_1 ve M_i olan hiperbol
    P = K + r * u                         -> kameradan cikan yon isini

Matematik ve sayisal ornek: docs/Drone_Hunter_Hiperbolik_Konumlama.pdf,
deney: experiments/hyperbolic/hyperbolic_localization.py.

Burada tek seferlik konum cozumu var (fuse_locate). Zaman icinde takip icin
tracking/position_tracker.py ayni olcum modelini EKF ile kullanir.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

C_SOUND = 343.0  # m/s (20 C); c ~ 331.3 + 0.606 * T(C)


def speed_of_sound(temp_c: float) -> float:
    return 331.3 + 0.606 * float(temp_c)


def tdoa(P: np.ndarray, mics: np.ndarray, c: float = C_SOUND) -> np.ndarray:
    """Gercek konum P icin mikrofon 1'e gore varis zamani farklari (saniye), uzunluk n-1."""
    d = np.linalg.norm(np.asarray(mics) - np.asarray(P), axis=1)
    return (d[1:] - d[0]) / c


def bearing_rad(P: np.ndarray, cam: np.ndarray) -> float:
    """Kameradan drone'a 2B yon acisi (radyan, x ekseninden saat yonu tersine)."""
    v = np.asarray(P, float) - np.asarray(cam, float)
    return float(np.arctan2(v[1], v[0]))


def initial_guess(mics: np.ndarray, dts: np.ndarray, c: float = C_SOUND, extent: float = 600.0,
                  n: int = 241, center: Optional[np.ndarray] = None) -> np.ndarray:
    """Gauss-Newton icin kaba baslangic: 2B izgarada hiperbol artiklarini en aza indiren nokta."""
    mics = np.asarray(mics, float)
    c0 = mics.mean(0) if center is None else np.asarray(center, float)
    g = np.linspace(-extent, extent, n)
    X, Y = np.meshgrid(g + c0[0], g + c0[1])
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    d = np.linalg.norm(pts[:, None, :] - mics[None], axis=2)
    err = ((d[:, 1:] - d[:, :1]) - c * np.asarray(dts)[None]) ** 2
    return pts[np.argmin(err.sum(1))]


def fuse_locate(mics: Optional[np.ndarray] = None, dts: Optional[np.ndarray] = None, sigma_t: float = 1e-4,
                cams: Sequence[np.ndarray] = (), angles: Sequence[float] = (), sigma_ang: float = np.radians(0.5),
                x0: Optional[np.ndarray] = None, c: float = C_SOUND, iters: int = 60, max_step: float = 200.0):
    """Ses hiperbolleri + kamera yonleri ile 2B konum (agirlikli Gauss-Newton).

    Her artik kendi sigma'sina bolunur: guvenilir sensor daha cok soz sahibi olur.
    Donus: (konum, kovaryans). Kovaryans (J^T J)^-1, olcum gurultusu dogru ise
    konum belirsizligidir.
    """
    if x0 is None:
        if mics is not None and dts is not None and len(mics) >= 3:
            x0 = initial_guess(mics, dts, c=c)
        else:
            raise ValueError("Baslangic tahmini (x0) ya da en az 3 mikrofon gerekli")
    x = np.asarray(x0, dtype=float).copy()
    J = None
    for _ in range(iters):
        res, J = _residuals(x, mics, dts, sigma_t, cams, angles, sigma_ang, c)
        try:
            dx = np.linalg.lstsq(J, -res, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        n = np.linalg.norm(dx)
        if not np.isfinite(n):
            break
        if n > max_step:                         # uzakta adimlar patlamasin
            dx *= max_step / n
        x = x + dx
        if n < 1e-7:
            break
    _, J = _residuals(x, mics, dts, sigma_t, cams, angles, sigma_ang, c)
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.inf)
    return x, cov


def _residuals(x, mics, dts, sigma_t, cams, angles, sigma_ang, c):
    res, J = [], []
    if mics is not None and dts is not None:
        mics = np.asarray(mics, float)
        r = np.maximum(np.linalg.norm(x - mics, axis=1), 1e-6)
        s = c * sigma_t
        for i in range(1, len(mics)):
            res.append(((r[i] - r[0]) - c * dts[i - 1]) / s)
            J.append(((x - mics[i]) / r[i] - (x - mics[0]) / r[0]) / s)
    for K, a in zip(cams, angles):
        v = x - np.asarray(K, float)
        q = max(v @ v, 1e-9)
        res.append(wrap_rad(np.arctan2(v[1], v[0]) - a) / sigma_ang)
        J.append(np.array([-v[1], v[0]]) / q / sigma_ang)
    return np.array(res), np.array(J)


def wrap_rad(a: float) -> float:
    return (float(a) + np.pi) % (2 * np.pi) - np.pi
