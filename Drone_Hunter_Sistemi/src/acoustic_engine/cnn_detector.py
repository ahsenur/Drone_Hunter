"""
Egitilmis akustik CNN'i calisma aninda kullanan dedektor.

Egitim (ml/acoustic/) ile calisma ani AYNI ozellik fonksiyonunu kullanir
(acoustic_engine/features.logmel, 16 kHz, 0.5 sn pencere). Model ciktisi tek bir
pencerenin drone olasiligidir. Svanstrom degerlendirmesinde karar klip duzeyinde
pencere olasiliklarinin ORTALAMASIYLA verildigi icin burada da son `smooth_windows`
pencerenin ortalamasi esikle karsilastirilir (tek pencerelik ani sicramalar alarm uretmez).

torch yalnizca model yuklenirken ice aktarilir; `prob_fn` verilerek (ornegin testte)
torch olmadan da kullanilabilir.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, Optional

import numpy as np

from acoustic_engine.features import SR, WIN, logmel

ProbFn = Callable[[np.ndarray], float]     # (64, 51) log-mel -> olasilik


def _load_torch_prob_fn(model_path, device: str = "cpu") -> ProbFn:
    import torch
    from acoustic_engine.cnn_model import AcousticCNN

    ckpt = torch.load(str(model_path), map_location=device)
    model = AcousticCNN(frontend=ckpt.get("frontend", "cmn"))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def prob_fn(feat: np.ndarray) -> float:
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(feat, dtype=np.float32))[None, None]
            return float(torch.sigmoid(model(x.to(device)))[0, 0])

    return prob_fn


class AcousticDroneDetector:
    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        threshold: float = 0.5,
        smooth_windows: int = 3,
        prob_fn: Optional[ProbFn] = None,
        device: str = "cpu",
    ) -> None:
        if prob_fn is None:
            if model_path is None:
                raise ValueError("model_path ya da prob_fn verilmeli")
            if not Path(model_path).exists():
                raise FileNotFoundError(
                    f"Akustik model bulunamadi: {model_path} (models/*.pt git disidir; "
                    "ml/acoustic/run_acoustic_v2.ps1 ile uretilir)")
            prob_fn = _load_torch_prob_fn(model_path, device)
        self.prob_fn = prob_fn
        self.threshold = float(threshold)
        self._recent: Deque[float] = deque(maxlen=max(1, int(smooth_windows)))
        self.model_path = str(model_path) if model_path else None

    def window_prob(self, audio: np.ndarray, sr: int) -> float:
        """Son 0.5 sn icin drone olasiligi. sr 16 kHz degilse yeniden orneklenir."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if int(sr) != SR:
            from acoustic_engine.features import resample_to_sr
            x = resample_to_sr(x, int(sr), SR)
        if len(x) > WIN:
            x = x[-WIN:]
        return float(self.prob_fn(logmel(x)))

    def update(self, audio: np.ndarray, sr: int) -> Dict[str, object]:
        p = self.window_prob(audio, sr)
        self._recent.append(p)
        smoothed = float(np.mean(self._recent))
        return {
            "prob": round(p, 4),
            "smoothed_prob": round(smoothed, 4),
            "detected": smoothed >= self.threshold,
            "windows": len(self._recent),
        }

    def reset(self) -> None:
        self._recent.clear()


def decide_acoustic_detection(threats, cnn: Optional[Dict[str, object]]):
    """
    Bant analizi (eski) ile CNN kararini birlestirir.

    cnn None ise (classifier="bands") eski davranis: en guclu bant esigi asan tehdit.
    cnn varsa TESPIT KARARINI CNN VERIR: bantlarda enerji olsa da (araba, konusma)
    CNN drone demiyorsa olay uretilmez; bant bilgisi yalnizca ek bilgi (dominant frekans,
    yaklasik mesafe) olarak tasinir.

    Doner: None ya da {"band_label", "confidence", "threat_level", "distance_m", "meta"}
    """
    strongest = max(threats, key=lambda t: float(t.get("enerji", 0.0))) if threats else None
    if cnn is None:
        if strongest is None:
            return None
        return {
            "target_id": str(strongest.get("id", "acoustic_target")),
            "band_label": str(strongest.get("band_label", "ACOUSTIC_TARGET")),
            "confidence": min(1.0, float(strongest.get("enerji", 0.0)) * 20.0),
            "threat_level": "medium" if strongest.get("tip") == "SINYAL" else "high",
            "distance_m": float(strongest.get("metre", 0.0)),
            "meta": {"classifier": "bands", "signature_type": strongest.get("tip", "unknown"),
                     "dominant_freq": strongest.get("dominant_freq")},
        }
    if not cnn.get("detected"):
        return None
    p = float(cnn["smoothed_prob"])
    return {
        "target_id": "acoustic_cnn",
        "band_label": "IHA",
        "confidence": p,
        "threat_level": "high" if p >= 0.8 else "medium",
        # Bant enerjisinden turetilen mesafe fiziksel bir olcum degil; CNN modunda tasinmaz.
        "distance_m": None,
        "meta": {"classifier": "cnn", "cnn_prob": cnn["prob"], "cnn_smoothed_prob": p,
                 "dominant_freq": strongest.get("dominant_freq") if strongest else None,
                 "band_energy_label": strongest.get("band_label") if strongest else None},
    }
