"""
Kamera icin birlesik veri: acik drone verisi (pathikg, yalnizca drone) + Svanstrom normal kamera
(drone/kus/ucak/helikopter). Model drone'u bulmayi ilkinden, drone OLMAYAN ucan cisimleri ayirmayi
ikincisinden ogrenir. Iki veride de drone = sinif 0, etiketler uyumlu.

Test: Svanstrom test videolari (data.yaml'in yanindaki test_meta.json ile yanlis alarm olcumu).
Pathikg test kumesi ayrica degerlendirilir (eski modele gore drone yakalamada gerileme var mi?).
"""
from __future__ import annotations

import pathlib

HOME = pathlib.Path.home()
PATHIKG = HOME / "data" / "drone_vision" / "yolo"
SVAN = HOME / "data" / "drone_vision_svanstrom" / "yolo"


def main():
    for p in (PATHIKG / "images" / "train", SVAN / "images" / "train", SVAN / "images" / "test"):
        if not p.exists():
            raise SystemExit(f"eksik: {p}")
    out = SVAN / "combined.yaml"
    lines = [
        f"path: {SVAN.as_posix()}",
        "train:",
        f"  - {(PATHIKG / 'images' / 'train').as_posix()}",
        f"  - {(SVAN / 'images' / 'train').as_posix()}",
        "val:",
        f"  - {(PATHIKG / 'images' / 'val').as_posix()}",
        f"  - {(SVAN / 'images' / 'val').as_posix()}",
        f"test: {(SVAN / 'images' / 'test').as_posix()}",
        "names:", "  0: drone", "  1: bird", "  2: airplane", "  3: helicopter",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
