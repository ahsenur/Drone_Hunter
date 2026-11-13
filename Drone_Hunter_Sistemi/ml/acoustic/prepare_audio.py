"""
Akustik veri hazirlama: DADS (egitim/dogrulama) + Svanstrom (bagimsiz test).

Dikkat edilen tuzaklar:
 1) SURE IPUCU: DADS'ta drone klipleri ~0.5 sn, drone'suz klipler ~4 sn.
    - Tum ornekler 0.5 sn pencereye cevrilir (drone kliplerinin dogal uzunlugu).
    - Kisa klipler sifirla DEGIL, tekrarlanarak uzatilir (sessiz kuyruk ipucu olmasin).
    - Drone'suz kliplerden, drone kliplerinin SURE DAGILIMINA gore parca kesilip
      ayni sekilde tekrarlanir; iki sinifta tekrar orani ve etkin sure ayni olur.
    - Pencere basina sure/tekrar bilgisi kaydedilir; egitim betigi bu bilgiyle
      tek basina ne kadar dogruluk alinabildigini raporlar (kisayol testi).
 2) SIZINTI: Ayni klipten cikan pencereler ayni bolumde kalir. Ayrica komsu
    satirlar ayni kayittan kesilmis olabilecegi icin dogrulama kumesi, her
    parquet dosyasinda HER ETIKET icin o etiketin satirlarinin SON %15'lik
    bitisik blogudur (rastgele satir degil; ve iki sinif da dogrulamada bulunur).
 3) UZUN KLIP BASKINLIGI: Uzun kliplerden en fazla MAX_WINDOWS pencere alinir.
 4) BAGIMSIZ TEST: Svanstrom kayitlari egitimde hic kullanilmaz; farkli
    mikrofon/ortam oldugu icin genelleme olcusudur.

Kullanim (Windows, egitim ortami):
    python ml\\acoustic\\prepare_audio.py --inspect      # once sema ve etiketleri gor
    python ml\\acoustic\\prepare_audio.py                # hazirla
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from acoustic_engine.features import (  # noqa: E402
    SR, WIN, decode_wav_bytes, logmel, loop_to_length, resample_to_sr,
)

HOME = pathlib.Path.home()
MIN_LEN = int(0.25 * SR)       # bundan kisa klip atilir
MAX_WINDOWS = 8                # uzun klipten en fazla bu kadar tam pencere
VAL_FRACTION = 0.15


def find_columns(schema_names):
    audio_col = next((c for c in schema_names if c.lower() in ("audio", "wav", "sound")), None)
    label_col = next((c for c in schema_names if c.lower() in ("label", "labels", "class", "target")), None)
    if audio_col is None or label_col is None:
        raise SystemExit(f"Ses/etiket sutunu bulunamadi. Sutunlar: {schema_names}")
    return audio_col, label_col


def iter_parquet(path, batch_size=256):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    audio_col, label_col = find_columns(pf.schema_arrow.names)
    row = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=[audio_col, label_col]):
        audios = batch.column(0).to_pylist()
        labels = batch.column(1).to_pylist()
        for a, y in zip(audios, labels):
            if isinstance(a, dict):
                data = a.get("bytes")
                name = a.get("path") or ""
            else:
                data, name = a, ""
            yield row, data, int(y), name
            row += 1


def inspect(dads_dir):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(str(pathlib.Path(dads_dir) / "*.parquet")))
    if not files:
        raise SystemExit(f"{dads_dir} icinde parquet yok")
    for f in files:
        pf = pq.ParquetFile(f)
        print(f"\n== {os.path.basename(f)}  satir={pf.metadata.num_rows}")
        print("   sema:", pf.schema_arrow)
        counts, lens, names = {}, {}, []
        for row, data, y, name in iter_parquet(f):
            counts[y] = counts.get(y, 0) + 1
            if row < 400:
                try:
                    x, sr = decode_wav_bytes(data)
                    lens.setdefault(y, []).append(len(x) / sr)
                except Exception as e:  # noqa: BLE001
                    lens.setdefault(y, []).append(-1)
                    if row < 3:
                        print("   cozulemedi:", e)
            if row < 3:
                names.append(name)
        print("   etiket sayilari:", counts)
        print("   ornek dosya adlari:", names)
        for y, v in lens.items():
            v = np.array(v)
            print(f"   etiket {y}: ilk {len(v)} klip sure ort {v[v > 0].mean():.2f} sn, min {v.min():.2f}, max {v.max():.2f}")


def windows_from_clip(x, rng, label, ref_lens=None):
    """(pencereler, meta) doner. meta: (etkin_sure_sn, tekrarlandi_mi).

    Drone klipleri: kisaysa tekrarla uzat, uzunsa tam pencereler.
    Drone'suz klipler: her pencere icin, drone kliplerinin uzunluk dagilimindan
    (ref_lens) bir uzunluk cekilir; o uzunlukta parca kesilip ayni sekilde
    tekrarlanir. Boylece iki sinifta da "kac sn gercek ses + tekrar" dagilimi
    ayni olur ve model sureyi/tekrari ipucu olarak kullanamaz.
    """
    out, meta = [], []
    n = len(x)
    if n < MIN_LEN:
        return out, meta
    if n < WIN:
        out.append(loop_to_length(x, WIN))
        meta.append((n / SR, 1))
        return out, meta
    k = min(MAX_WINDOWS, n // WIN)
    n_slots = n // WIN
    offset = int(rng.integers(0, n - n_slots * WIN + 1))      # izgarayi rastgele kaydir
    slots = rng.choice(n_slots, size=k, replace=False)
    for s in slots:
        start = offset + int(s) * WIN
        seg = x[start:start + WIN].astype(np.float32)
        if label == 0 and ref_lens is not None and len(ref_lens):
            L = int(min(rng.choice(ref_lens), WIN))
            if L < WIN:
                st = int(rng.integers(0, WIN - L + 1))
                out.append(loop_to_length(seg[st:st + L], WIN))
                meta.append((L / SR, 1))
                continue
        out.append(seg)
        meta.append((WIN / SR, 0))
    return out, meta


def drone_length_distribution(files):
    """Ilk gecis: drone kliplerinin ornek sayilari (sure eslestirme icin)."""
    import wave, io
    lens = []
    for f in files:
        for _, data, y, _ in iter_parquet(f):
            if y != 1:
                continue
            try:
                with wave.open(io.BytesIO(data), "rb") as w:
                    lens.append(int(w.getnframes() * SR / w.getframerate()))
            except Exception:  # noqa: BLE001
                pass
    lens = np.array([v for v in lens if v >= MIN_LEN], dtype=np.int64)
    return lens


def prepare_dads(dads_dir, out_dir, seed):
    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(str(pathlib.Path(dads_dir) / "*.parquet")))
    if not files:
        raise SystemExit(f"{dads_dir} icinde parquet yok")
    import pyarrow.parquet as pq
    ref_lens = drone_length_distribution(files)
    if len(ref_lens) == 0:
        raise SystemExit("Hic drone (etiket 1) klibi bulunamadi; --inspect ile etiketleri kontrol et.")
    print(f"  drone klip sureleri: n={len(ref_lens)}, medyan {np.median(ref_lens) / SR:.2f} sn, "
          f"pencereden kisa orani %{100 * np.mean(ref_lens < WIN):.0f}")
    buckets = {"train": {"X": [], "y": [], "g": [], "dur": [], "loop": []},
               "val": {"X": [], "y": [], "g": [], "dur": [], "loop": []}}
    skipped = 0
    for fi, f in enumerate(files):
        pf = pq.ParquetFile(f)
        n_rows = pf.metadata.num_rows
        _, label_col = find_columns(pf.schema_arrow.names)
        labels = np.asarray(pq.read_table(f, columns=[label_col]).column(0).to_pylist())
        val_rows = set()
        for lab in np.unique(labels):
            rows = np.flatnonzero(labels == lab)
            val_rows.update(rows[int(len(rows) * (1 - VAL_FRACTION)):].tolist())
        t0 = time.time()
        for row, data, y, _ in iter_parquet(f):
            try:
                x, sr = decode_wav_bytes(data)
                x = resample_to_sr(x, sr)
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            wins, meta = windows_from_clip(x, rng, 1 if y == 1 else 0, ref_lens)
            split = "val" if row in val_rows else "train"
            b = buckets[split]
            for w, (d, lp) in zip(wins, meta):
                b["X"].append(logmel(w).astype(np.float16))
                b["y"].append(1 if y == 1 else 0)
                b["g"].append(fi * 10_000_000 + row)
                b["dur"].append(d)
                b["loop"].append(lp)
        print(f"  {os.path.basename(f)}: {n_rows} klip, {time.time() - t0:.0f} sn")
    stats = {"skipped_undecodable": skipped,
             "drone_clip_median_s": float(np.median(ref_lens) / SR),
             "drone_clip_share_under_1s": float(np.mean(ref_lens < WIN))}
    for split, b in buckets.items():
        y = np.array(b["y"], dtype=np.int8)
        np.savez_compressed(pathlib.Path(out_dir) / f"dads_{split}.npz",
                            X=np.stack(b["X"]), y=y, group=np.array(b["g"], dtype=np.int64),
                            dur=np.array(b["dur"], dtype=np.float32), looped=np.array(b["loop"], dtype=np.int8))
        loop = np.array(b["loop"])
        stats[split] = {
            "windows": int(len(y)), "drone": int(y.sum()), "no_drone": int((y == 0).sum()),
            "looped_share_drone": float(loop[y == 1].mean()) if (y == 1).any() else None,
            "looped_share_no_drone": float(loop[y == 0].mean()) if (y == 0).any() else None,
        }
    return stats


def prepare_svanstrom(sv_dir, out_dir):
    files = sorted(glob.glob(str(pathlib.Path(sv_dir) / "**" / "Audio" / "*.wav"), recursive=True))
    if not files:
        raise SystemExit(f"{sv_dir} altinda Audio/*.wav bulunamadi")
    X, y, cls, clip = [], [], [], []
    for ci, f in enumerate(files):
        name = os.path.basename(f).upper()
        c = "DRONE" if name.startswith("DRONE") else "HELICOPTER" if name.startswith("HELICOPTER") else "BACKGROUND"
        with open(f, "rb") as fh:
            x, sr = decode_wav_bytes(fh.read())
        x = resample_to_sr(x, sr)
        for k in range(len(x) // WIN):                 # tam, tekrarsiz, bitisik pencereler
            X.append(logmel(x[k * WIN:(k + 1) * WIN]).astype(np.float16))
            y.append(1 if c == "DRONE" else 0)
            cls.append(c)
            clip.append(ci)
    np.savez_compressed(pathlib.Path(out_dir) / "svanstrom_test.npz",
                        X=np.stack(X), y=np.array(y, dtype=np.int8), cls=np.array(cls),
                        clip=np.array(clip, dtype=np.int32),
                        files=np.array([os.path.basename(f) for f in files]))
    return {"clips": len(files), "windows": len(X)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dads-dir", default=str(HOME / "data" / "dads"))
    ap.add_argument("--svanstrom-dir", default=str(HOME / "data" / "svanstrom"))
    ap.add_argument("--out-dir", default=str(HOME / "data" / "acoustic_prep"))
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.inspect:
        inspect(a.dads_dir)
        return
    os.makedirs(a.out_dir, exist_ok=True)
    print("Svanstrom test kumesi hazirlaniyor...")
    sv = prepare_svanstrom(a.svanstrom_dir, a.out_dir)
    print("  ", sv)
    print("DADS hazirlaniyor (birkac dakika surebilir)...")
    st = prepare_dads(a.dads_dir, a.out_dir, a.seed)
    st["svanstrom"] = sv
    with open(pathlib.Path(a.out_dir) / "prep_stats.json", "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=2, ensure_ascii=False)
    print(json.dumps(st, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
