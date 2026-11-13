"""
Kucuk CNN: 0.5 sn log-mel (64x51) -> drone olasiligi (logit).

Iki on-isleme secenegi (frontend):
  "cmn":  her ornegin ortalamasi cikarilir (ses siddeti ipucu olmasin).
  "pcen": Per-Channel Energy Normalization. Her frekans bandini kendi yavas
          degisen arka plan seviyesine gore normalize eder; mikrofon, mesafe
          ve sabit ortam gurultusu farklarina karsi daha dayanikli olmasi
          beklenir (Wang ve ark., 2017). Parametreleri egitimle ogrenilir.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class PCEN(nn.Module):
    def __init__(self, n_mels: int = 64, s: float = 0.04, alpha: float = 0.98,
                 delta: float = 2.0, r: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.s = s
        self.eps = eps
        # pozitif kalmalari icin log uzayinda ogrenilir, frekans bandi basina
        self.log_alpha = nn.Parameter(torch.full((n_mels,), float(torch.log(torch.tensor(alpha)))))
        self.log_delta = nn.Parameter(torch.full((n_mels,), float(torch.log(torch.tensor(delta)))))
        self.log_r = nn.Parameter(torch.full((n_mels,), float(torch.log(torch.tensor(r)))))

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        # logmel: (B, 1, F, T); log-mel guc -> mel guc
        E = torch.exp(logmel.clamp(max=30.0))
        T = E.shape[-1]
        # zaman ekseninde birinci dereceden IIR yumusatma; baslangic: pencere ortalamasi
        m = E.mean(dim=-1)
        Ms = []
        for t in range(T):
            m = (1.0 - self.s) * m + self.s * E[..., t]
            Ms.append(m)
        M = torch.stack(Ms, dim=-1)
        alpha = self.log_alpha.exp().clamp(max=1.0)[None, None, :, None]
        delta = self.log_delta.exp()[None, None, :, None]
        r = self.log_r.exp().clamp(max=1.0)[None, None, :, None]
        return (E / (self.eps + M) ** alpha + delta) ** r - delta ** r


class AcousticCNN(nn.Module):
    def __init__(self, width: int = 16, dropout: float = 0.3, frontend: str = "cmn") -> None:
        super().__init__()
        if frontend not in ("cmn", "pcen"):
            raise ValueError(frontend)
        self.frontend = frontend
        if frontend == "pcen":
            self.pcen = PCEN()
            self.in_bn = nn.BatchNorm2d(1)
        self.features = nn.Sequential(
            _block(1, width), _block(width, width * 2), _block(width * 2, width * 4), _block(width * 4, width * 8),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width * 8, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 64, 51) log-mel
        if self.frontend == "pcen":
            x = self.in_bn(self.pcen(x))
        else:
            x = x - x.mean(dim=(2, 3), keepdim=True)
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        return self.head(x)
