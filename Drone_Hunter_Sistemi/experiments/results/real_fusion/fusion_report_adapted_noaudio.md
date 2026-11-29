# Gercek dedektor ciktilariyla fuzyon (ses modeli: adapted_noaudio)

Degerler 10 rastgele sanal eslestirmenin ortalamasi. Senaryo adlarindaki sayi bozulma seviyesi (3 = en agir).

## AUC

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.800 | 0.674 | 0.526 | 0.800 | 0.800 | 0.674 | 0.526 | 0.500 | 0.500 | 0.664 |
| Yalniz termal | 0.699 | 0.699 | 0.699 | 0.510 | 0.699 | 0.699 | 0.510 | 0.697 | 0.666 | 0.620 |
| Yalniz ses | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Ortalama | 0.782 | 0.686 | 0.699 | 0.777 | 0.782 | 0.686 | 0.517 | 0.697 | 0.666 | 0.681 |
| Noisy-OR | 0.775 | 0.681 | 0.698 | 0.775 | 0.775 | 0.681 | 0.517 | 0.697 | 0.666 | 0.678 |
| Ogrenilen sabit agirlik (temiz veri) | 0.778 | 0.691 | 0.701 | 0.747 | 0.778 | 0.691 | 0.517 | 0.697 | 0.666 | 0.672 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.774 | 0.692 | 0.701 | 0.742 | 0.774 | 0.692 | 0.517 | 0.697 | 0.666 | 0.668 |
| **Kaliteye duyarli agirlik (bizim)** | 0.780 | 0.687 | 0.691 | 0.783 | 0.780 | 0.687 | 0.505 | 0.697 | 0.663 | 0.711 |
| Senaryoya ozel egitilmis sabit agirlik | 0.781 | 0.690 | 0.701 | 0.788 | 0.784 | 0.690 | 0.520 | 0.697 | 0.666 | - |
| Sizinti kontrolu: skorsuz, yalniz kalite (0.5 olmali) | 0.500 | 0.494 | 0.495 | 0.496 | 0.500 | 0.494 | 0.495 | 0.500 | 0.503 | 0.501 |


## Tespit orani, yanlis alarm %1'de (her senaryoda en iyi esik)

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.018 | 0.059 | 0.053 | 0.018 | 0.018 | 0.059 | 0.053 | 0.000 | 0.000 | 0.026 |
| Yalniz termal | 0.003 | 0.003 | 0.003 | 0.051 | 0.003 | 0.003 | 0.051 | 0.002 | 0.112 | 0.003 |
| Yalniz ses | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Ortalama | 0.384 | 0.195 | 0.009 | 0.055 | 0.384 | 0.195 | 0.055 | 0.002 | 0.112 | 0.164 |
| Noisy-OR | 0.318 | 0.152 | 0.004 | 0.024 | 0.318 | 0.152 | 0.055 | 0.002 | 0.112 | 0.132 |
| Ogrenilen sabit agirlik (temiz veri) | 0.391 | 0.205 | 0.065 | 0.118 | 0.391 | 0.205 | 0.082 | 0.002 | 0.112 | 0.168 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.397 | 0.212 | 0.065 | 0.117 | 0.397 | 0.212 | 0.082 | 0.002 | 0.112 | 0.171 |
| **Kaliteye duyarli agirlik (bizim)** | 0.388 | 0.141 | 0.043 | 0.106 | 0.388 | 0.141 | 0.030 | 0.002 | 0.071 | 0.163 |
| Senaryoya ozel egitilmis sabit agirlik | 0.387 | 0.186 | 0.063 | 0.109 | 0.384 | 0.176 | 0.078 | 0.002 | 0.112 | - |
| Sizinti kontrolu: skorsuz, yalniz kalite (0.5 olmali) | 0.000 | 0.010 | 0.011 | 0.011 | 0.000 | 0.010 | 0.010 | 0.000 | 0.012 | 0.009 |


## SAHA: esik temiz veride bir kez sabitlendi -> tespit orani

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.081 | 0.044 | 0.000 | 0.081 | 0.081 | 0.044 | 0.000 | 0.000 | 0.000 | 0.088 |
| Yalniz termal | 0.259 | 0.259 | 0.259 | 0.000 | 0.259 | 0.259 | 0.000 | 0.258 | 0.011 | 0.148 |
| Yalniz ses | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Ortalama | 0.584 | 0.267 | 0.002 | 0.047 | 0.584 | 0.267 | 0.000 | 0.547 | 0.284 | 0.284 |
| Noisy-OR | 0.577 | 0.302 | 0.048 | 0.047 | 0.577 | 0.302 | 0.000 | 0.040 | 0.000 | 0.281 |
| Ogrenilen sabit agirlik (temiz veri) | 0.578 | 0.245 | 0.000 | 0.028 | 0.578 | 0.245 | 0.000 | 0.000 | 0.000 | 0.253 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.576 | 0.254 | 0.000 | 0.025 | 0.576 | 0.254 | 0.000 | 0.000 | 0.000 | 0.252 |
| **Kaliteye duyarli agirlik (bizim)** | 0.578 | 0.043 | 0.000 | 0.005 | 0.578 | 0.043 | 0.000 | 0.000 | 0.000 | 0.159 |
| Senaryoya ozel egitilmis sabit agirlik | - | - | - | - | - | - | - | - | - | - |


## SAHA: ayni sabit esikle yanlis alarm orani (hedef 0.010)

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.035 | 0.007 | 0.000 | 0.035 | 0.035 | 0.007 | 0.000 | 0.000 | 0.000 | 0.035 |
| Yalniz termal | 0.047 | 0.047 | 0.047 | 0.000 | 0.047 | 0.047 | 0.000 | 0.048 | 0.000 | 0.026 |
| Yalniz ses | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Ortalama | 0.037 | 0.018 | 0.000 | 0.005 | 0.037 | 0.018 | 0.000 | 0.100 | 0.061 | 0.038 |
| Noisy-OR | 0.084 | 0.046 | 0.032 | 0.026 | 0.084 | 0.046 | 0.000 | 0.033 | 0.000 | 0.058 |
| Ogrenilen sabit agirlik (temiz veri) | 0.032 | 0.014 | 0.000 | 0.000 | 0.032 | 0.014 | 0.000 | 0.000 | 0.000 | 0.027 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.031 | 0.014 | 0.000 | 0.000 | 0.031 | 0.014 | 0.000 | 0.000 | 0.000 | 0.027 |
| **Kaliteye duyarli agirlik (bizim)** | 0.032 | 0.001 | 0.000 | 0.000 | 0.032 | 0.001 | 0.000 | 0.000 | 0.000 | 0.009 |
| Senaryoya ozel egitilmis sabit agirlik | - | - | - | - | - | - | - | - | - | - |
