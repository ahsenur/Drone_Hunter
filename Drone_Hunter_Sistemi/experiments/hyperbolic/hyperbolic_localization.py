"""
Pasif hiperbolik konumlama: drone'un yerini (dolayisiyla uzakligini) ses varis zamani farklarindan (TDOA)
ve kamera/termal yon olcumlerinden bulur. Hicbir sinyal yayilmaz.

Temel fikir
-----------
Drone'un sesi, birbirinden metrelerce uzaga yerlestirilmis mikrofonlara farkli zamanlarda ulasir.
Mikrofon i ile referans mikrofon 1 arasindaki varis zamani farki dt_i olcuLurse:

    |P - M_i| - |P - M_1| = c * dt_i          (c = ses hizi, ~343 m/s)

Bu denklemi saglayan P noktalarinin kumesi odaklari M_1 ve M_i olan bir HIPERBOLDUR (3B'de hiperboloit).
Birden fazla hiperbolun kesistigi nokta drone'un yeridir.

Kamera ya da termal kamera ise drone'un YONUNU verir (goruntudeki konumdan aci). Bu, kameradan cikan bir
isindir: P = K + r * u (K kamera konumu, u birim yon, r bilinmeyen uzaklik). Isin ile tek bir hiperbolun
kesisimi kapali formulle cozulur (bkz. ray_hyperbola_range).

Hepsi birlikte agirlikli en kucuk kareler ile cozulur (fuse_locate): her olcum kendi belirsizligiyle
(sigma) agirliklandirilir. Ses icin sigma_t (saniye), kamera icin sigma_aci (radyan).

Calistirma (proje kokunden):
    python experiments/hyperbolic/hyperbolic_localization.py          # ornek + simulasyon + grafikler
"""
from __future__ import annotations

import pathlib
from typing import Optional, Sequence

import numpy as np

C_SOUND = 343.0  # m/s (20 C'de); sicaklikla degisir: c ~ 331.3 + 0.606 * T(C)


# ---------------------------------------------------------------- olcum modeli
def tdoa(P: np.ndarray, mics: np.ndarray, c: float = C_SOUND) -> np.ndarray:
    """Gercek konum P icin mikrofon 1'e gore varis zamani farklari (saniye), uzunluk n-1."""
    d = np.linalg.norm(mics - P, axis=1)
    return (d[1:] - d[0]) / c


def bearing(P: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Kameradan drone'a birim yon vektoru (2B'de aci, 3B'de yon)."""
    v = P - cam
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- 1) isin + tek hiperbol (kapali formul)
def ray_hyperbola_range(cam: np.ndarray, u: np.ndarray, m_ref: np.ndarray, m_i: np.ndarray, D: float) -> Optional[float]:
    """Kamera isini P = cam + r u ile hiperbol |P - m_i| - |P - m_ref| = D kesisimi -> r (uzaklik).

    Koordinatlari m_ref merkezli yazarsak (a = cam - m_ref, b = m_i - m_ref):
        |a + r u - b| = |a + r u| + D
    Iki tarafin karesi alinip duzenlenince r'de ikinci dereceden bir denklem cikar. Kamera referans
    mikrofonun yanindaysa (a = 0) denklem dogrusala iner:
        r = (|b|^2 - D^2) / (2 (D + b.u))
    Genel durum icin ikinci dereceden denklem sayisal olarak cozulur ve tutarli (pozitif, D isaretine
    uyan) kok secilir.
    """
    a = cam - m_ref
    b = m_i - m_ref
    if np.allclose(a, 0):
        den = 2 * (D + b @ u)
        if abs(den) < 1e-12:
            return None
        r = (b @ b - D * D) / den
        return float(r) if r > 0 else None
    # |a + r u - b|^2 = (|a + r u| + D)^2  ->  -2 (a + r u).b + |b|^2 = 2 D |a + r u| + D^2
    # g(r) = -2(a.b + r u.b) + |b|^2 - D^2 - 2 D |a + r u| = 0 : tek degiskenli, kokunu bul
    def g(r):
        return -2 * (a @ b + r * (u @ b)) + b @ b - D * D - 2 * D * np.linalg.norm(a + r * u)
    rs = np.linspace(0.1, 5000, 50001)
    gs = np.array([g(r) for r in rs])
    idx = np.where(np.sign(gs[:-1]) != np.sign(gs[1:]))[0]
    if len(idx) == 0:
        return None
    lo, hi = rs[idx[0]], rs[idx[0] + 1]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.sign(g(lo)) == np.sign(g(mid)):
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


# ---------------------------------------------------------------- 2) birlesik agirlikli en kucuk kareler
def fuse_locate(mics: Optional[np.ndarray] = None, dts: Optional[np.ndarray] = None, sigma_t: float = 1e-4,
                cams: Sequence[np.ndarray] = (), dirs: Sequence[np.ndarray] = (), sigma_ang: float = np.radians(0.5),
                x0: Optional[np.ndarray] = None, c: float = C_SOUND, iters: int = 60) -> np.ndarray:
    """Ses hiperbolleri + kamera yonleri ile drone konumu (Gauss-Newton, agirlikli).

    Artiklar (her biri kendi sigma'sina bolunur, yani guvenilirlik agirligi):
      ses   : (|x - M_i| - |x - M_1| - c dt_i) / (c sigma_t)
      kamera: yonden sapma acisi ~ |(x - K) x u| / |x - K| / sigma_ang   (2B'de capraz carpim)
    """
    dim = (mics.shape[1] if mics is not None else len(cams[0]))
    if x0 is None:
        x0 = np.full(dim, 30.0)
    x = np.asarray(x0, dtype=float).copy()
    for _ in range(iters):
        res, J = [], []
        if mics is not None and dts is not None:
            r = np.linalg.norm(x - mics, axis=1)
            r = np.maximum(r, 1e-6)
            s = c * sigma_t
            for i in range(1, len(mics)):
                res.append(((r[i] - r[0]) - c * dts[i - 1]) / s)
                J.append(((x - mics[i]) / r[i] - (x - mics[0]) / r[0]) / s)
        for K, u in zip(cams, dirs):
            v = x - K
            n = max(np.linalg.norm(v), 1e-6)
            if dim == 2:
                cr = v[0] * u[1] - v[1] * u[0]                      # sin(aci) * |v|
                res.append(cr / n / sigma_ang)
                grad = (np.array([u[1], -u[0]]) / n - cr * v / n ** 3) / sigma_ang
                J.append(grad)
            else:
                raise NotImplementedError("3B kamera yonu: su an yalniz 2B destekleniyor")
        res = np.array(res); J = np.array(J)
        dx = np.linalg.lstsq(J, -res, rcond=None)[0]
        step = 1.0
        while step > 1e-3 and not np.all(np.isfinite(x + step * dx)):
            step /= 2
        x = x + step * dx
        if np.linalg.norm(step * dx) < 1e-7:
            break
    return x


def initial_guess(mics: np.ndarray, dts: np.ndarray, c: float = C_SOUND, extent: float = 600, n: int = 241) -> np.ndarray:
    """Gauss-Newton icin kaba baslangic: 2B izgarada hiperbol artiklarini en aza indiren nokta."""
    g = np.linspace(-extent, extent, n)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    d = np.linalg.norm(pts[:, None, :] - mics[None], axis=2)
    err = ((d[:, 1:] - d[:, :1]) - c * dts[None]) ** 2
    return pts[np.argmin(err.sum(1))]


# ---------------------------------------------------------------- ornek ve simulasyon
def worked_example():
    mics = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    P = np.array([60.0, 80.0])
    cam = np.array([0.0, 0.0])
    d = np.linalg.norm(mics - P, axis=1)
    dts = tdoa(P, mics)
    u = bearing(P, cam)
    r = ray_hyperbola_range(cam, u, mics[0], mics[1], C_SOUND * dts[0])
    x_tdoa = fuse_locate(mics, dts, x0=initial_guess(mics, dts))
    x_all = fuse_locate(mics, dts, cams=[cam], dirs=[u], x0=cam + u * r)
    return dict(mics=mics, P=P, cam=cam, d=d, dts=dts, angle_deg=float(np.degrees(np.arctan2(u[1], u[0]))),
                r_ray=r, x_tdoa=x_tdoa, x_all=x_all)


def monte_carlo(P=np.array([60.0, 80.0]), baselines=(2, 5, 10, 20, 30, 50), sigma_t=1e-4, sigma_deg=0.5,
                n=1500, seed=0):
    """Mikrofon araligina gore uzaklik hatasi: (a) kamera + 2 mik, (b) 4 mik, (c) hepsi birlikte."""
    rng = np.random.default_rng(seed)
    out = []
    true_range = np.linalg.norm(P)
    for B in baselines:
        mics4 = np.array([[0, 0], [B, 0], [0, B], [B, B]], float)
        cam = np.zeros(2)
        e_a, e_b, e_c = [], [], []
        dt_true = tdoa(P, mics4)
        u_true = bearing(P, cam)
        ang_true = np.arctan2(u_true[1], u_true[0])
        for _ in range(n):
            dts = dt_true + rng.normal(0, sigma_t, 3)
            a = ang_true + rng.normal(0, np.radians(sigma_deg))
            u = np.array([np.cos(a), np.sin(a)])
            r = ray_hyperbola_range(cam, u, mics4[0], mics4[1], C_SOUND * dts[0])
            e_a.append(abs(r - true_range) if r else np.nan)
            x0 = cam + u * (r if r and r < 2000 else 100)
            xb = fuse_locate(mics4, dts, sigma_t=sigma_t, x0=x0)
            e_b.append(abs(np.linalg.norm(xb) - true_range))
            xc = fuse_locate(mics4, dts, sigma_t=sigma_t, cams=[cam], dirs=[u], sigma_ang=np.radians(sigma_deg), x0=x0)
            e_c.append(abs(np.linalg.norm(xc) - true_range))
        med = lambda e: float(np.nanmedian(e))
        out.append(dict(baseline=B, cam_2mic=med(e_a), mic4=med(e_b), fused=med(e_c)))
    return out


def plots(outdir: pathlib.Path, ex, mc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mics, P = ex["mics"], ex["P"]
    g = np.linspace(-20, 120, 700)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X, Y], -1)
    d = [np.linalg.norm(pts - m, axis=-1) for m in mics]
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.contour(X, Y, d[1] - d[0], levels=[C_SOUND * ex["dts"][0]], colors="#c44e52", linewidths=2, linestyles="solid")
    ax.contour(X, Y, d[2] - d[0], levels=[C_SOUND * ex["dts"][1]], colors="#55a868", linewidths=2, linestyles="solid")
    u = np.array([np.cos(np.radians(ex["angle_deg"])), np.sin(np.radians(ex["angle_deg"]))])
    ray = np.array([ex["cam"], ex["cam"] + 140 * u])
    ax.plot(ray[:, 0], ray[:, 1], "--", color="#4c72b0", lw=2)
    ax.scatter(mics[:, 0], mics[:, 1], marker="^", s=90, color="k", zorder=5)
    for i, m in enumerate(mics):
        ax.annotate(f"M{i + 1}", m, textcoords="offset points", xytext=(6, -12), fontsize=10)
    ax.scatter([P[0]], [P[1]], s=160, marker="*", color="#dd8452", zorder=6)
    ax.annotate("drone (60, 80)\nuzaklik 100 m", P, textcoords="offset points", xytext=(8, 6), fontsize=10)
    ax.plot([], [], color="#c44e52", lw=2, label="hiperbol: M1-M2 zaman farki")
    ax.plot([], [], color="#55a868", lw=2, label="hiperbol: M1-M3 zaman farki")
    ax.plot([], [], "--", color="#4c72b0", lw=2, label="kamera yon cizgisi (53,1°)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(-20, 120); ax.set_ylim(-20, 120); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("Hiperboller ve kamera yonu ayni noktada kesisir")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(outdir / "hiperbol_kesisim.png", dpi=150); plt.close(fig)

    B = [m["baseline"] for m in mc]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(B, [m["cam_2mic"] for m in mc], "o-", label="kamera + 2 mikrofon (kapali formul)", color="#4c72b0")
    ax.plot(B, [m["mic4"] for m in mc], "s-", label="4 mikrofon (yalniz ses hiperbolleri)", color="#c44e52")
    ax.plot(B, [m["fused"] for m in mc], "^-", label="hepsi birlikte (agirlikli)", color="#55a868", lw=2.2)
    ax.set_yscale("log"); ax.set_xlabel("mikrofonlar arasi mesafe (m)"); ax.set_ylabel("medyan uzaklik hatasi (m)")
    ax.set_title("Drone 100 m'de; zaman hatasi 0,1 ms, kamera aci hatasi 0,5°")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(outdir / "hata_vs_aralik.png", dpi=150); plt.close(fig)


def main():
    root = pathlib.Path(__file__).resolve().parents[2]
    outdir = root / "experiments" / "results" / "hyperbolic"
    outdir.mkdir(parents=True, exist_ok=True)
    ex = worked_example()
    print("Mikrofon uzakliklari (m):", np.round(ex["d"], 3))
    print("Varis zamani farklari (ms):", np.round(ex["dts"] * 1e3, 3))
    print("Kamera acisi (derece):", round(ex["angle_deg"], 2))
    print("Isin + hiperbol uzakligi (m):", round(ex["r_ray"], 3))
    print("Yalniz ses (3 mik) konum:", np.round(ex["x_tdoa"], 3), "uzaklik", round(float(np.linalg.norm(ex["x_tdoa"])), 3))
    print("Hepsi birlikte konum:", np.round(ex["x_all"], 3))
    mc = monte_carlo()
    for m in mc:
        print(m)
    import json
    (outdir / "monte_carlo.json").write_text(json.dumps(mc, indent=1), encoding="utf-8")
    plots(outdir, ex, mc)
    print("grafikler:", outdir)


if __name__ == "__main__":
    main()
