"""
Kontrollu bozulmalar ve bozulma etiketini BILMEYEN kalite ozellikleri (numpy + cv2).

Bozulmalar gercek kosullarin basit modelleridir; fiziksel olarak birebir degildir:
  kamera (V):   sis (gri sise karisim), karanlik (isik azalir + sensor gurultusu),
                gurultu (Gauss), bulaniklik (odak/hareket yerine Gauss bulanikligi)
  termal (IR):  gurultu, bulaniklik, dusuk kontrast (termal "crossover": hedef ile arka plan
                sicakliklari yaklasinca goruntu duzlesir)
  ses (A):      pembe gurultu, klibin kendi RMS'ine gore SNR (+10 / 0 / -10 dB)

Kalite ozellikleri bozulmanin ADINI kullanmaz; yalnizca girdinin kendisinden hesaplanir.
Ogrenilen guvenilirlik modeli bunlara bakarak "bu sensore su an ne kadar guvenmeliyim?" der.
Boylece ayni model sahada da calisir (sahada kimse "su an sis var" etiketi vermez).
"""
from __future__ import annotations

import numpy as np

V_CONDITIONS = [("clean", 0)] + [(k, l) for k in ("fog", "dark", "noise", "blur") for l in (1, 2, 3)]
IR_CONDITIONS = [("clean", 0)] + [(k, l) for k in ("noise", "blur", "lowcontrast") for l in (1, 2, 3)]
A_CONDITIONS = [("clean", 0)] + [("noise", l) for l in (1, 2, 3)]

_V = {"fog": (0.5, 0.7, 0.85), "dark": (0.35, 0.18, 0.08), "noise": (15, 30, 50), "blur": (1.5, 3.0, 5.0)}
_IR = {"noise": (10, 20, 35), "blur": (1.0, 2.0, 3.5), "lowcontrast": (0.5, 0.3, 0.15)}
A_SNR_DB = {1: 10.0, 2: 0.0, 3: -10.0}


def _blur(img, sigma):
    import cv2
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def _to_u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def degrade_image(img: np.ndarray, sensor: str, kind: str, level: int, rng: np.random.Generator) -> np.ndarray:
    """img: uint8 BGR (H, W, 3). Ayni boyutta uint8 dondurur."""
    if kind == "clean":
        return img
    x = img.astype(np.float32)
    if sensor == "V":
        p = _V[kind][level - 1]
        if kind == "fog":
            x = x * (1 - p) + 210.0 * p
        elif kind == "dark":
            x = x * p + rng.normal(0, 4.0, x.shape)
        elif kind == "noise":
            x = x + rng.normal(0, p, x.shape)
        elif kind == "blur":
            x = _blur(x, p)
    else:
        p = _IR[kind][level - 1]
        if kind == "noise":
            n = rng.normal(0, p, x.shape[:2])[..., None]       # termal gri: tum kanallara ayni
            x = x + n
        elif kind == "blur":
            x = _blur(x, p)
        elif kind == "lowcontrast":
            m = x.mean()
            x = m + (x - m) * p
    return _to_u8(x)


def image_quality(img: np.ndarray) -> dict:
    """Bozulma etiketini bilmeden: parlaklik, kontrast, keskinlik, gurultu tahmini."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    hp = g - cv2.blur(g, (3, 3))
    return {
        "q_bright": float(g.mean() / 255.0),
        "q_contrast": float(g.std() / 255.0),
        "q_sharp": float(np.log1p(lap.var())),
        "q_noise": float(np.log1p(np.mean(np.abs(hp)))),
    }


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.normal(0, 1, n)
    f = np.fft.rfft(w)
    k = np.arange(len(f), dtype=np.float64)
    k[0] = 1.0
    x = np.fft.irfft(f / np.sqrt(k), n)
    return (x / (x.std() + 1e-12)).astype(np.float32)


def degrade_audio(x: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    if level == 0:
        return x
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
    noise = pink_noise(len(x), rng) * rms / (10 ** (A_SNR_DB[level] / 20))
    y = x + noise
    peak = float(np.max(np.abs(y)))
    return (y / peak * 0.99 if peak > 1 else y).astype(np.float32)


def audio_quality(win: np.ndarray) -> dict:
    p = np.abs(np.fft.rfft(win * np.hanning(len(win)))) ** 2 + 1e-12
    return {
        "q_level_db": float(10 * np.log10(np.mean(win ** 2) + 1e-12)),
        "q_flatness": float(np.exp(np.mean(np.log(p))) / np.mean(p)),
        "q_lowratio": float(p[: len(p) // 8].sum() / p.sum()),
    }
