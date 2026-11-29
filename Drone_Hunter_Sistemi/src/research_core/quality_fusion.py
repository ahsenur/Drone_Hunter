"""
Kaliteye duyarli, ogrenilen guvenilirlik agirlikli karar fuzyonu (yalnizca numpy).

Her sensor s icin dedektor olasiligi p_s ve o anki girdiden hesaplanan kalite ozellikleri q_s
(parlaklik, kontrast, keskinlik, gurultu / ses seviyesi, spektral duzluk ...) gelir.
Fuzyon skoru (logit):

    z = b + SUM_s m_s * [ w_s(q_s) * logit(p_s) + c_s(q_s) ]
    w_s(q) = softplus(a_s . q~ + a0_s)   >= 0   (guvenilirlik agirligi)
    c_s(q) = d_s . q~ + d0_s                    (o kalitede "sessizlik" ne kadar kanit?)

m_s: sensor veri gonderiyor mu (0/1). Sensor yoksa hic katki yapmaz; yeniden egitim gerekmez.
q~: egitim verisinin ortalama/std'si ile olceklenmis kalite ozellikleri.

Neden bu bicim:
  * Ortama gore agirlik: sisli karede kameranin w'si kuculur, termalinki buyuk kalir.
    Agirlik bozulma ADINI degil, girdinin olculebilir kalitesini kullanir (sahada etiket yok).
  * Yorumlanabilir: her karede "hangi sensore ne kadar guvenildi" sayi olarak okunur.
  * Kucuk: sensor basina birkac parametre; az veriyle asiri ogrenmez.
  * w_s = 1, c_s = 0 secilirse klasik logit-toplam (naive Bayes) fuzyonuna indirgenir.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def softplus(x):
    return np.logaddexp(0.0, x)


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class QualityAwareFusion:
    def __init__(self, sensors: Mapping[str, Sequence[str]]):
        """sensors: {"V": ["q_bright", ...], "IR": [...], "A": [...]} (sira onemli)."""
        self.sensors = {s: list(f) for s, f in sensors.items()}
        self.mu: Dict[str, np.ndarray] = {}
        self.sd: Dict[str, np.ndarray] = {}
        self.params: Dict[str, Dict[str, np.ndarray]] = {}
        self.bias = 0.0
        self.use_quality = True

    # ---------- egitim ----------
    def fit(self, data: Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], y: np.ndarray,
            use_quality: bool = True, epochs: int = 400, lr: float = 0.05, l2: float = 1e-3,
            seed: int = 0) -> "QualityAwareFusion":
        """data[s] = (p (n,), Q (n, k), mask (n,)); y (n,) 0/1. Tam yigin Adam."""
        rng = np.random.default_rng(seed)
        y = np.asarray(y, dtype=np.float64)
        self.use_quality = use_quality
        X = {}
        for s, (p, Q, m) in data.items():
            Q = np.asarray(Q, dtype=np.float64)
            m = np.asarray(m, dtype=np.float64)
            sel = m > 0
            self.mu[s] = Q[sel].mean(0) if sel.any() else np.zeros(Q.shape[1])
            self.sd[s] = Q[sel].std(0) + 1e-6 if sel.any() else np.ones(Q.shape[1])
            Qn = (Q - self.mu[s]) / self.sd[s]
            if not use_quality:
                Qn = np.zeros_like(Qn)
            X[s] = (logit(p) * m, Qn, m)
            k = Q.shape[1]
            self.params[s] = {"a": rng.normal(0, 0.01, k), "a0": np.array(0.5413),   # softplus(0.54)=1
                              "d": np.zeros(k), "d0": np.zeros(())}
        pos = y.mean()
        self.bias = float(np.log(pos / (1 - pos))) if 0 < pos < 1 else 0.0
        theta = self._pack()
        mom, vel = np.zeros_like(theta), np.zeros_like(theta)
        for t in range(1, epochs + 1):
            self._unpack(theta)
            g = self._grad(X, y, l2)
            mom = 0.9 * mom + 0.1 * g
            vel = 0.999 * vel + 0.001 * g * g
            theta = theta - lr * (mom / (1 - 0.9 ** t)) / (np.sqrt(vel / (1 - 0.999 ** t)) + 1e-8)
        self._unpack(theta)
        return self

    def _pack(self):
        parts = [np.array([self.bias])]
        for s in self.sensors:
            P = self.params[s]
            parts += [P["a"], np.atleast_1d(P["a0"]), P["d"], np.atleast_1d(P["d0"])]
        return np.concatenate(parts)

    def _unpack(self, theta):
        i = 1
        self.bias = float(theta[0])
        for s, feats in self.sensors.items():
            k = len(feats)
            P = self.params[s]
            P["a"] = theta[i:i + k]; i += k
            P["a0"] = theta[i]; i += 1
            P["d"] = theta[i:i + k]; i += k
            P["d0"] = theta[i]; i += 1

    def _grad(self, X, y, l2):
        z = np.full(len(y), self.bias)
        cache = {}
        for s in self.sensors:
            l, Qn, m = X[s]
            P = self.params[s]
            u = Qn @ P["a"] + P["a0"]
            w = softplus(u)
            z += w * l + m * (Qn @ P["d"] + P["d0"])
            cache[s] = (l, Qn, m, u)
        r = (sigmoid(z) - y) / len(y)                     # dL/dz (ortalama log-kayip)
        grads = [np.array([r.sum()])]
        for s in self.sensors:
            l, Qn, m, u = cache[s]
            P = self.params[s]
            gu = r * l * sigmoid(u)                       # softplus' = sigmoid
            gd = r * m
            grads += [Qn.T @ gu + l2 * P["a"], np.array([gu.sum()]), Qn.T @ gd + l2 * P["d"], np.array([gd.sum()])]
        return np.concatenate(grads)

    # ---------- kullanim ----------
    def weights(self, s: str, Q: np.ndarray) -> np.ndarray:
        Qn = (np.atleast_2d(np.asarray(Q, dtype=np.float64)) - self.mu[s]) / self.sd[s]
        if not self.use_quality:
            Qn = np.zeros_like(Qn)
        return softplus(Qn @ self.params[s]["a"] + self.params[s]["a0"])

    def score(self, data: Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
        n = len(next(iter(data.values()))[0])
        z = np.full(n, self.bias)
        for s in self.sensors:
            if s not in data:
                continue
            p, Q, m = data[s]
            m = np.asarray(m, dtype=np.float64)
            Qn = (np.asarray(Q, dtype=np.float64) - self.mu[s]) / self.sd[s]
            if not self.use_quality:
                Qn = np.zeros_like(Qn)
            P = self.params[s]
            w = softplus(Qn @ P["a"] + P["a0"])
            z += m * (w * logit(p) + Qn @ P["d"] + P["d0"])
        return sigmoid(z)

    def fuse_one(self, readings: Mapping[str, Optional[Tuple[float, Mapping[str, float]]]]):
        """Calisma ani: {"V": (p, {"q_bright": ..}), "IR": None, ...} -> (olasilik, {s: agirlik})."""
        data, used = {}, {}
        for s, feats in self.sensors.items():
            r = readings.get(s)
            if r is None:
                data[s] = (np.array([0.5]), self.mu[s][None, :], np.array([0.0]))
                continue
            p, q = r
            Q = np.array([[float(q[f]) for f in feats]])
            data[s] = (np.array([p]), Q, np.array([1.0]))
            used[s] = float(self.weights(s, Q)[0])
        return float(self.score(data)[0]), used

    # ---------- kaydet / yukle ----------
    def to_dict(self):
        return {"sensors": self.sensors, "bias": self.bias, "use_quality": self.use_quality,
                "mu": {s: v.tolist() for s, v in self.mu.items()},
                "sd": {s: v.tolist() for s, v in self.sd.items()},
                "params": {s: {k: np.asarray(v).tolist() for k, v in P.items()} for s, P in self.params.items()}}

    @classmethod
    def from_dict(cls, d):
        m = cls(d["sensors"])
        m.bias = float(d["bias"])
        m.use_quality = bool(d.get("use_quality", True))
        m.mu = {s: np.array(v) for s, v in d["mu"].items()}
        m.sd = {s: np.array(v) for s, v in d["sd"].items()}
        m.params = {s: {k: np.array(v) for k, v in P.items()} for s, P in d["params"].items()}
        return m

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
