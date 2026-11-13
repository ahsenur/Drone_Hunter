"""
Akustik olayin acisi nereden gelir? (orkestratorden ayrildi, donanimsiz test edilebilsin diye)

angle_mode:
  "band_sector" : ESKI davranis. Frekans bandina gore SABIT aci (IHA -> 120 derece ...).
                  Bu fiziksel bir yon olcumu DEGILDIR; yalnizca ekranda sektor gostermek icindir.
  "tdoa"        : Iki mikrofonlu GCC-PHAT yon kestirimi (acoustic_engine/tdoa.py).
                  Korelasyon zayifsa aci None olur (olay yine tespit olarak kalir).
  "none"        : Akustik yalnizca tespit/siniflandirma verir, aci vermez.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from acoustic_engine.tdoa import fusion_bearing_from_pair

BAND_SECTOR_DEG = {"ARABA": 35.0, "INSAN": 80.0, "IHA": 120.0, "ROKET_BENZERI": 155.0}
ANGLE_MODES = ("band_sector", "tdoa", "none")


def acoustic_angle(
    mode: str,
    band_label: str,
    stereo=None,
    fs: float = 22050.0,
    mic_distance_m: float = 0.2,
    min_confidence: float = 0.2,
    mic_a_left: bool = True,
) -> Tuple[Optional[float], Dict[str, object]]:
    """(aci_veya_None, metadata) doner. stereo: (kanal_A, kanal_B) ya da None."""
    if mode not in ANGLE_MODES:
        raise ValueError(f"bilinmeyen angle_mode: {mode!r} (gecerli: {ANGLE_MODES})")
    if mode == "band_sector":
        return BAND_SECTOR_DEG.get(band_label, 90.0), {"angle_method": "band_sector", "sector_only": True}
    if mode == "none":
        return None, {"angle_method": "none", "sector_only": False}

    if stereo is None:
        return None, {"angle_method": "tdoa", "tdoa_status": "no_stereo", "sector_only": False}
    res = fusion_bearing_from_pair(stereo[0], stereo[1], fs, mic_distance_m, min_confidence, mic_a_left)
    if res is None:
        return None, {"angle_method": "tdoa", "tdoa_status": "weak_correlation", "sector_only": False}
    return res["fusion_angle_deg"], {
        "angle_method": "tdoa",
        "tdoa_status": "ok",
        "tdoa_confidence": round(res["confidence"], 3),
        "tdoa_tau_us": round(res["tau_s"] * 1e6, 1),
        "sector_only": False,
    }
