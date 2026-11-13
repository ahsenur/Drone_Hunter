"""
Akustik model icin ortak ozellik cikarimi (yalnizca numpy).

Egitimde ve calisma aninda AYNI fonksiyon kullanilmali; yoksa model
egitimde gordugunden farkli bir girdi alir.

Girdi: 16 kHz mono, 0.5 sn pencere (8000 ornek), float32 [-1, 1].
Cikti: log-mel spektrogram, sekil (64, 51), float32.

Neden 0.5 sn: DADS'taki drone kliplerinin neredeyse hepsi tam 0.5 sn. 1 sn pencere
kullanmak bu klipleri tekrarlayarak uzatmayi gerektiriyordu; tekrar, gercek kayitlarda
olmayan yapay bir periyodiklik ekliyor ve modelin gercek veriye genellemesini bozuyordu.
"""
from __future__ import annotations

import io
import wave

import numpy as np

SR = 16000
WIN = SR // 2       # 0.5 sn
N_FFT = 512
WIN_LEN = 400       # 25 ms
HOP = 160           # 10 ms
N_MELS = 64
FMIN = 50.0
FMAX = 8000.0
N_FRAMES = 1 + WIN // HOP   # 51


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def _build_mel_fb() -> np.ndarray:
    n_bins = N_FFT // 2 + 1
    fft_freqs = np.linspace(0, SR / 2, n_bins)
    mel_pts = np.linspace(_hz_to_mel(FMIN), _hz_to_mel(FMAX), N_MELS + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((N_MELS, n_bins), dtype=np.float64)
    for i in range(N_MELS):
        lo, ce, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (fft_freqs - lo) / max(ce - lo, 1e-9)
        down = (hi - fft_freqs) / max(hi - ce, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb.astype(np.float32)


MEL_FB = _build_mel_fb()
_WINDOW = np.hanning(WIN_LEN + 1)[:-1].astype(np.float32)   # periyodik Hann


def logmel(x: np.ndarray) -> np.ndarray:
    """WIN uzunlukta pencereden (64, 51) log-mel. Uzunluk WIN degilse kirpar/dongulur."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) != WIN:
        x = loop_to_length(x, WIN) if len(x) < WIN else x[:WIN]
    pad = N_FFT // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    starts = np.arange(N_FRAMES) * HOP
    idx = starts[:, None] + np.arange(WIN_LEN)[None, :] + (N_FFT - WIN_LEN) // 2
    frames = xp[idx] * _WINDOW
    spec = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)   # (frames, bins)
    mel = MEL_FB @ power.T                                           # (mels, frames)
    return np.log(mel + 1e-6).astype(np.float32)


def loop_to_length(x: np.ndarray, n: int) -> np.ndarray:
    """Kisa klibi sifirla doldurmak yerine tekrar ederek uzatir.
    Sifir doldurma 'sessiz kuyruk = kisa klip' ipucu yaratir; model bunu ogrenebilir."""
    if len(x) == 0:
        return np.zeros(n, dtype=np.float32)
    reps = int(np.ceil(n / len(x)))
    return np.tile(x, reps)[:n].astype(np.float32)


def decode_wav_bytes(data: bytes):
    """PCM WAV baytlarini (float32 mono, ornekleme hizi) olarak cozer. Sadece stdlib."""
    with wave.open(io.BytesIO(data), "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        a = v.astype(np.float32) / float(1 << 23)
    else:
        raise ValueError(f"Desteklenmeyen ornek genisligi: {sw}")
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def resample_to_sr(x: np.ndarray, sr: int, target: int = SR) -> np.ndarray:
    if sr == target:
        return x.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(sr), int(target))
    return resample_poly(x, target // g, int(sr) // g).astype(np.float32)
