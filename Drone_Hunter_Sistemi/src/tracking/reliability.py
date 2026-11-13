"""
Ortama gore ogrenilen sensor guvenilirligi (olcum gurultusu R).

Sorun: Kalman'daki olcum gurultusu (R) su an sabit bir tablodan geliyor
(kamera 2, akustik 8 derece). Oysa siste kameranin, ruzgarli/gurultulu ortamda
akustigin hatasi buyur. Sabit R ile filtre siste kameraya fazla guvenir.

Cozum: her sensor icin kucuk bir sinir agi, ortam ozelliklerinden (sis, gurultu,
gece ...) o sensorun ACI HATASININ VARYANSINI tahmin eder:

    log(sigma^2) = MLP(x)          x = [sis, gurultu, ...]

Egitim: etiketli kayitlardan (gercek aci biliniyor) artiklar r = olcum - gercek
toplanir; Gauss negatif log-olabilirligi en kucuklenir:

    NLL = 0.5 * ( s + r^2 * exp(-s) ),   s = log(sigma^2)

Aykiri olcumler (akustikte yansima) varyansi sisirir; oysa aykirilari Kalman'in kapi
testi zaten eler, R'nin temsil etmesi gereken "normal" olcum hatasidir. Bu yuzden
`fit(robust_passes>0)`: egit -> |r| > outlier_sigma * sigma olanlari at -> yeniden egit.

Bu, sinir agi egitimindeki agirlik ogrenmesinin aynisidir (geri yayilim + Adam),
yalnizca hedef "dogru sinif" degil "hata ne kadar buyuk" sorusudur. Model sadece
numpy kullanir; ogrenilen sigma dogrudan Kalman'a R olarak verilir
(BearingTracker(reliability=...)). Fuzyon agirligi olarak da 1/sigma^2 kullanilabilir.

Sinir: gercek etiketli sisli/acik kayit henuz yok. Deney (experiments/reliability_eval.py)
sentetik veriyle yontemi dogrular; gercek kayit gelince ayni `fit` kullanilir.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np


@dataclass
class _SourceNet:
    W1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float
    x_mean: np.ndarray
    x_std: np.ndarray
    history: List[float] = field(default_factory=list)

    def forward(self, X: np.ndarray):
        Xn = (X - self.x_mean) / self.x_std
        if self.W1.size == 0:                              # dogrusal model (hidden=0)
            return Xn @ self.w2 + self.b2, Xn, None
        H = np.tanh(Xn @ self.W1 + self.b1)
        return H @ self.w2 + self.b2, Xn, H

    def to_dict(self) -> Dict[str, object]:
        return {"W1": self.W1.tolist(), "b1": self.b1.tolist(), "w2": self.w2.tolist(), "b2": float(self.b2),
                "x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist()}

    @classmethod
    def from_dict(cls, d) -> "_SourceNet":
        W1 = np.asarray(d["W1"], dtype=float)
        return cls(W1=W1 if W1.size else np.zeros((len(d["x_mean"]), 0)), b1=np.asarray(d["b1"], dtype=float),
                   w2=np.asarray(d["w2"], dtype=float), b2=float(d["b2"]),
                   x_mean=np.asarray(d["x_mean"], dtype=float), x_std=np.asarray(d["x_std"], dtype=float))


class SensorReliabilityModel:
    def __init__(
        self,
        features: Sequence[str],
        hidden: int = 8,
        min_std_deg: float = 0.5,
        max_std_deg: float = 60.0,
        fallback_std_deg: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.features = list(features)
        self.hidden = int(hidden)
        self.min_std_deg = float(min_std_deg)
        self.max_std_deg = float(max_std_deg)
        self.fallback_std_deg = dict(fallback_std_deg or {})
        self.nets: Dict[str, _SourceNet] = {}

    # -- egitim ---------------------------------------------------------------
    def fit(
        self,
        source: str,
        X: np.ndarray,
        residual_deg: np.ndarray,
        epochs: int = 400,
        lr: float = 0.02,
        batch: int = 256,
        l2: float = 1e-4,
        seed: int = 0,
        robust_passes: int = 2,
        outlier_sigma: float = 3.0,
    ) -> List[float]:
        """Tek bir sensor icin modeli egitir. Epoch basina ortalama NLL listesini doner
        (tum gecislerin egrileri ardisik). Atilan aykiri orani `self.outlier_fraction[source]`."""
        X = np.asarray(X, dtype=float).reshape(len(residual_deg), -1)
        r = np.asarray(residual_deg, dtype=float)
        if X.shape[1] != len(self.features):
            raise ValueError(f"X {X.shape[1]} sutun, beklenen {len(self.features)} ({self.features})")
        keep = np.ones(len(r), dtype=bool)
        history: List[float] = []
        for p in range(int(robust_passes) + 1):
            self._fit_once(source, X[keep], r[keep], epochs, lr, batch, l2, seed + p)
            history.extend(self.nets[source].history)
            if p == robust_passes:
                break
            s, _, _ = self.nets[source].forward(X)
            sigma = np.exp(0.5 * np.clip(s, -20, 20))
            new_keep = np.abs(r) <= outlier_sigma * sigma
            if new_keep.sum() < 0.5 * len(r) or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        self.nets[source].history = history
        if not hasattr(self, "outlier_fraction"):
            self.outlier_fraction = {}
        self.outlier_fraction[source] = float(1.0 - keep.mean())
        return history

    def _fit_once(self, source, X, r, epochs, lr, batch, l2, seed) -> None:
        r2 = np.square(r)
        rng = np.random.default_rng(seed)
        d, h = X.shape[1], self.hidden
        x_mean, x_std = X.mean(axis=0), X.std(axis=0) + 1e-8
        net = _SourceNet(
            W1=rng.normal(0, 1 / np.sqrt(d), (d, h)), b1=np.zeros(h),
            w2=rng.normal(0, 0.1, h if h else d), b2=float(np.log(r2.mean() + 1e-9)),
            x_mean=x_mean, x_std=x_std,
        )
        params = [net.W1, net.b1, net.w2] if h else [net.w2]
        m = [np.zeros_like(p) for p in params] + [0.0]
        v = [np.zeros_like(p) for p in params] + [0.0]
        step = 0
        n = len(r2)
        for _ in range(epochs):
            order = rng.permutation(n)
            losses = []
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                s, Xn, H = net.forward(X[idx])
                s = np.clip(s, -20, 20)
                e = np.exp(-s)
                losses.append(float(np.mean(0.5 * (s + r2[idx] * e))))
                g_s = 0.5 * (1.0 - r2[idx] * e) / len(idx)           # dNLL/ds
                if h:
                    g_w2 = H.T @ g_s + l2 * net.w2
                    g_H = np.outer(g_s, net.w2) * (1 - H ** 2)
                    grads = [Xn.T @ g_H + l2 * net.W1, g_H.sum(axis=0), g_w2]
                else:
                    grads = [Xn.T @ g_s + l2 * net.w2]
                grads.append(float(g_s.sum()))
                step += 1
                for i, g in enumerate(grads):                         # Adam
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * np.square(g)
                    upd = lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
                    if i < len(params):
                        params[i] -= upd
                    else:
                        net.b2 -= float(upd)
            net.history.append(float(np.mean(losses)))
        self.nets[source] = net

    # -- kullanim -------------------------------------------------------------
    def _vector(self, context: Mapping[str, float]) -> np.ndarray:
        return np.array([[float(context.get(f, 0.0)) for f in self.features]])

    def std(self, source: str, context: Mapping[str, float]) -> Optional[float]:
        """Ogrenilmis aci std'si (derece). Model yoksa fallback, o da yoksa None."""
        net = self.nets.get(source)
        if net is None:
            fb = self.fallback_std_deg.get(source)
            return None if fb is None else float(fb)
        s, _, _ = net.forward(self._vector(context))
        return float(np.clip(np.exp(0.5 * float(s[0])), self.min_std_deg, self.max_std_deg))

    def std_table(self, context: Mapping[str, float], sources: Sequence[str] = ("vision", "thermal", "acoustic", "radar")) -> Dict[str, float]:
        out = {}
        for src in sources:
            value = self.std(src, context)
            if value is not None:
                out[src] = value
        return out

    def weights(self, context: Mapping[str, float]) -> Dict[str, float]:
        """Fuzyon agirligi olarak normalize 1/sigma^2."""
        inv = {k: 1.0 / (v * v) for k, v in self.std_table(context).items()}
        total = sum(inv.values()) or 1.0
        return {k: val / total for k, val in inv.items()}

    # -- kayit ----------------------------------------------------------------
    def save(self, path) -> None:
        data = {"features": self.features, "hidden": self.hidden, "min_std_deg": self.min_std_deg,
                "max_std_deg": self.max_std_deg, "fallback_std_deg": self.fallback_std_deg,
                "nets": {k: n.to_dict() for k, n in self.nets.items()}}
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "SensorReliabilityModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(data["features"], data["hidden"], data["min_std_deg"], data["max_std_deg"], data["fallback_std_deg"])
        model.nets = {k: _SourceNet.from_dict(v) for k, v in data["nets"].items()}
        return model
