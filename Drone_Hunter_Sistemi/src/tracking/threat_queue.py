"""
Tehdit oncelik kuyrugu: hedefleri tahmini VARIS ZAMANINA gore siralayan min-heap.

Neden: ayni anda birden fazla hedef varsa operatorun (ya da onleme sisteminin)
once en YAKIN hedefe degil, korunan bolgeye EN ERKEN ulasacak hedefe bakmasi
gerekir. 300 m'de 30 m/s ile gelen hedef (10 sn), 100 m'de 2 m/s ile suzulen
hedeften (50 sn) daha aciliyetlidir.

Nasil:
  1. Her hedef icin son `window_s` saniyedeki (zaman, mesafe) olcumlerine en
     kucuk kareler dogrusu oturtulur -> yaklasma hizi (m/s).
  2. Tahmini varis ANI (mutlak zaman) = t_son + (mesafe - koruma_yaricapi) / hiz.
     Mutlak zaman kullanildigi icin anahtar saat ilerledikce eskimez; "kalan
     sure" gerektiginde `varis_ani - simdi` ile hesaplanir.
  3. Anahtar (varis_ani, -tehdit_skoru) min-heap'e itilir. Uzaklasan / duran
     hedeflerin varis ani sonsuzdur; kendi aralarinda tehdit skoruyla siralanir.
  4. Bir hedef guncellenince eski heap girdisi silinmez, surumu eskir
     ("tembel silme"). Tepedeki eskimis girdiler `peek` sirasinda atilir.
     Boylece guncelleme O(log n), en acil hedef O(1) amortize.

Sinir (README'de de yaziyor): mesafe olcumunun kalitesi ETA'nin kalitesidir.
Su an akustik mesafe enerjiden formulle uretildigi icin yaklasiktir;
`range_source` alani hangi sensorun mesafesinin kullanildigini tasir.
"""
from __future__ import annotations

import heapq
import itertools
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

INF = math.inf


@dataclass
class ThreatEntry:
    target_id: str
    last_ts: float
    distance_m: float
    threat_score: float
    closing_speed_mps: Optional[float]      # + yaklasiyor, - uzaklasiyor, None: yetersiz veri
    arrival_ts: float                       # mutlak tahmini varis ani; INF: yaklasmiyor
    range_source: Optional[str] = None
    history: Deque[Tuple[float, float]] = field(default_factory=deque, repr=False)

    def eta_s(self, now: float) -> Optional[float]:
        if math.isinf(self.arrival_ts):
            return None
        return max(0.0, self.arrival_ts - float(now))

    def to_dict(self, now: float) -> Dict[str, object]:
        eta = self.eta_s(now)
        return {
            "target_id": self.target_id,
            "eta_s": None if eta is None else round(eta, 2),
            "distance_m": round(self.distance_m, 1),
            "closing_speed_mps": None if self.closing_speed_mps is None else round(self.closing_speed_mps, 2),
            "threat_score": round(self.threat_score, 3),
            "range_source": self.range_source,
        }


def closing_speed(history: Deque[Tuple[float, float]], min_span_s: float, min_points: int) -> Optional[float]:
    """(t, r) noktalarina en kucuk kareler egimi; yaklasma hizi = -egim."""
    if len(history) < min_points:
        return None
    t0 = history[0][0]
    if history[-1][0] - t0 < min_span_s:
        return None
    ts = [t - t0 for t, _ in history]
    rs = [r for _, r in history]
    n = len(ts)
    mt = sum(ts) / n
    mr = sum(rs) / n
    var_t = sum((t - mt) ** 2 for t in ts)
    if var_t <= 0:
        return None
    slope = sum((t - mt) * (r - mr) for t, r in zip(ts, rs)) / var_t
    return -slope


class ThreatPriorityQueue:
    def __init__(
        self,
        protect_radius_m: float = 0.0,
        window_s: float = 3.0,
        min_span_s: float = 0.5,
        min_points: int = 3,
        min_closing_mps: float = 0.5,
        max_age_s: float = 3.0,
    ) -> None:
        self.protect_radius_m = float(protect_radius_m)
        self.window_s = float(window_s)
        self.min_span_s = float(min_span_s)
        self.min_points = int(min_points)
        self.min_closing_mps = float(min_closing_mps)
        self.max_age_s = float(max_age_s)

        self._entries: Dict[str, ThreatEntry] = {}
        self._version: Dict[str, int] = {}
        self._heap: List[Tuple[float, float, int, str, int]] = []
        self._seq = itertools.count()

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, target_id: str) -> bool:
        return target_id in self._entries

    # -- guncelleme ---------------------------------------------------------
    def update(
        self,
        target_id: str,
        timestamp: float,
        distance_m: float,
        threat_score: float,
        range_source: Optional[str] = None,
        closing_speed_mps: Optional[float] = None,
    ) -> ThreatEntry:
        """closing_speed_mps verilirse (ornegin konum Kalman'inin hiz tahmini) mesafe
        gecmisine oturtulan dogru yerine o kullanilir; Kalman hizi daha az gurultuludur."""
        timestamp = float(timestamp)
        entry = self._entries.get(target_id)
        if entry is None:
            entry = ThreatEntry(target_id, timestamp, float(distance_m), float(threat_score), None, INF, range_source)
            self._entries[target_id] = entry
        if not entry.history or timestamp > entry.history[-1][0]:
            entry.history.append((timestamp, float(distance_m)))
        while entry.history and timestamp - entry.history[0][0] > self.window_s:
            entry.history.popleft()

        entry.last_ts = timestamp
        entry.distance_m = float(distance_m)
        entry.threat_score = float(threat_score)
        entry.range_source = range_source
        if closing_speed_mps is not None:
            entry.closing_speed_mps = float(closing_speed_mps)
        else:
            entry.closing_speed_mps = closing_speed(entry.history, self.min_span_s, self.min_points)
        entry.arrival_ts = self._arrival_ts(entry)
        self._push(entry)
        return entry

    def remove(self, target_id: str) -> bool:
        if target_id not in self._entries:
            return False
        del self._entries[target_id]
        self._version[target_id] = self._version.get(target_id, 0) + 1   # heap girdileri eskir
        return True

    def prune(self, now: float) -> List[str]:
        """`max_age_s`'ten uzun suredir guncellenmeyen hedefleri cikarir."""
        old = [tid for tid, e in self._entries.items() if float(now) - e.last_ts > self.max_age_s]
        for tid in old:
            self.remove(tid)
        return old

    # -- sorgu --------------------------------------------------------------
    def peek(self) -> Optional[ThreatEntry]:
        """En acil hedef (heap tepesi). Eskimis girdileri yol ustunde atar."""
        while self._heap:
            _, _, _, tid, version = self._heap[0]
            if tid in self._entries and self._version.get(tid) == version:
                return self._entries[tid]
            heapq.heappop(self._heap)
        return None

    def pop(self) -> Optional[ThreatEntry]:
        """En acil hedefi kuyruktan cikarir (ornegin onleme gorevine atandiginda)."""
        top = self.peek()
        if top is not None:
            self.remove(top.target_id)
        return top

    def ordered(self, now: float, k: Optional[int] = None) -> List[Dict[str, object]]:
        """Aciliyet sirasina gore ilk k hedef (gorsellestirme / log icin)."""
        items = sorted(self._entries.values(), key=lambda e: (e.arrival_ts, -e.threat_score))
        if k is not None:
            items = items[:k]
        return [e.to_dict(now) for e in items]

    # -- ic -----------------------------------------------------------------
    def _arrival_ts(self, entry: ThreatEntry) -> float:
        v = entry.closing_speed_mps
        if v is None or v < self.min_closing_mps:
            return INF
        remaining = max(0.0, entry.distance_m - self.protect_radius_m)
        return entry.last_ts + remaining / v

    def _push(self, entry: ThreatEntry) -> None:
        version = self._version.get(entry.target_id, 0) + 1
        self._version[entry.target_id] = version
        heapq.heappush(self._heap, (entry.arrival_ts, -entry.threat_score, next(self._seq), entry.target_id, version))
        # Cok fazla eskimis girdi biriktiyse heap'i bastan kur.
        if len(self._heap) > 4 * max(1, len(self._entries)) + 32:
            self._rebuild()

    def _rebuild(self) -> None:
        self._heap = [
            (e.arrival_ts, -e.threat_score, next(self._seq), tid, self._version[tid])
            for tid, e in self._entries.items()
        ]
        heapq.heapify(self._heap)
