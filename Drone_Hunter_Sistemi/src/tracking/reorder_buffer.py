"""
Zaman damgasina gore yeniden siralama tamponu (min-heap).

Sorun: kamera, termal ve akustik olaylar farkli gecikmelerle gelir. Ornegin
t=10.00'da olculen akustik olay, t=10.05'te olculen kamera olayindan SONRA
ulasabilir. Kalman filtresi ise olcumleri zaman sirasiyla ister; geriye dogru
bir guncelleme (dt < 0) filtreyi bozar.

Cozum: gelen olaylari olcum zamanina gore bir min-heap'e koy, `window_s`
kadar bekle, sonra en eskiden baslayarak cikar. Pencere icinde gec gelen olay
dogru yerine oturur. Pencereden de gec gelen olay ("cok gec") birakilir ve
sayilir; sayac sensor gecikmesini ayarlamak icin kullanilabilir.

Bedel: cikis `window_s` kadar gecikir. Kalman bu gecikmeyi `predict` ile
"simdi"ye tasiyarak telafi eder (bkz. BearingTracker.estimate).
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, Hashable, List, Optional, Set, Tuple


@dataclass(order=True)
class _Item:
    timestamp: float
    seq: int                       # ayni zaman damgasinda gelis sirasini korur
    payload: Any = field(compare=False)


class EventReorderBuffer:
    def __init__(self, window_s: float = 0.15, dedupe_capacity: int = 2048) -> None:
        if window_s < 0:
            raise ValueError("window_s negatif olamaz")
        self.window_s = float(window_s)
        self._heap: List[_Item] = []
        self._seq = itertools.count()
        self._last_released_ts: Optional[float] = None
        # Pipeline her dongude "son olay"i tekrar verebilir; ayni olayi iki kez
        # filtreye sokmamak icin (kaynak, zaman) anahtarlarini hatirla.
        self._seen: Set[Hashable] = set()
        self._seen_order: List[Hashable] = []
        self._dedupe_capacity = int(dedupe_capacity)
        self.dropped_late = 0
        self.dropped_duplicate = 0

    def __len__(self) -> int:
        return len(self._heap)

    def _remember(self, key: Hashable) -> bool:
        if key in self._seen:
            return False
        self._seen.add(key)
        self._seen_order.append(key)
        if len(self._seen_order) > self._dedupe_capacity:
            old = self._seen_order.pop(0)
            self._seen.discard(old)
        return True

    def push(self, timestamp: float, payload: Any, key: Optional[Hashable] = None) -> bool:
        """Olayi tampona ekler. Eklenmediyse (kopya ya da cok gec) False doner."""
        timestamp = float(timestamp)
        if key is not None and not self._remember(key):
            self.dropped_duplicate += 1
            return False
        if self._last_released_ts is not None and timestamp < self._last_released_ts:
            self.dropped_late += 1
            return False
        heapq.heappush(self._heap, _Item(timestamp, next(self._seq), payload))
        return True

    def pop_ready(self, now: float) -> List[Tuple[float, Any]]:
        """Olcum zamani `now - window_s`'ten eski olan olaylari zaman sirasiyla doner."""
        cutoff = float(now) - self.window_s
        out: List[Tuple[float, Any]] = []
        while self._heap and self._heap[0].timestamp <= cutoff:
            item = heapq.heappop(self._heap)
            self._last_released_ts = item.timestamp
            out.append((item.timestamp, item.payload))
        return out

    def flush(self) -> List[Tuple[float, Any]]:
        """Kalan her seyi sirayla bosaltir (kayit sonu, test)."""
        out: List[Tuple[float, Any]] = []
        while self._heap:
            item = heapq.heappop(self._heap)
            self._last_released_ts = item.timestamp
            out.append((item.timestamp, item.payload))
        return out
