# Gercek dedektor ciktilariyla fuzyon (ses modeli: adapted_framequality)

Degerler 10 rastgele sanal eslestirmenin ortalamasi. Senaryo adlarindaki sayi bozulma seviyesi (3 = en agir).

## AUC

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.803 | 0.680 | 0.526 | 0.803 | 0.803 | 0.680 | 0.526 | 0.500 | 0.500 | 0.669 |
| Yalniz termal | 0.699 | 0.699 | 0.699 | 0.508 | 0.699 | 0.699 | 0.508 | 0.697 | 0.666 | 0.618 |
| Yalniz ses | 0.977 | 0.977 | 0.977 | 0.977 | 0.767 | 0.767 | 0.977 | 0.976 | 0.976 | 0.939 |
| Ortalama | 0.963 | 0.960 | 0.966 | 0.972 | 0.828 | 0.783 | 0.968 | 0.966 | 0.967 | 0.909 |
| Noisy-OR | 0.965 | 0.961 | 0.965 | 0.970 | 0.821 | 0.779 | 0.968 | 0.965 | 0.966 | 0.910 |
| Ogrenilen sabit agirlik (temiz veri) | 0.976 | 0.961 | 0.973 | 0.978 | 0.856 | 0.791 | 0.967 | 0.972 | 0.973 | 0.921 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.980 | 0.971 | 0.976 | 0.980 | 0.854 | 0.804 | 0.970 | 0.975 | 0.975 | 0.933 |
| **Kaliteye duyarli agirlik (bizim)** | 0.976 | 0.976 | 0.976 | 0.981 | 0.880 | 0.876 | 0.976 | 0.971 | 0.975 | 0.954 |
| Senaryoya ozel egitilmis sabit agirlik | 0.976 | 0.967 | 0.971 | 0.983 | 0.820 | 0.768 | 0.974 | 0.967 | 0.977 | - |
| Sizinti kontrolu: skorsuz, yalniz kalite (0.5 olmali) | 0.500 | 0.709 | 0.702 | 0.460 | 0.789 | 0.816 | 0.701 | 0.500 | 0.420 | 0.685 |


## Tespit orani, yanlis alarm %1'de (her senaryoda en iyi esik)

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.020 | 0.062 | 0.053 | 0.020 | 0.020 | 0.062 | 0.053 | 0.000 | 0.000 | 0.029 |
| Yalniz termal | 0.001 | 0.001 | 0.001 | 0.050 | 0.001 | 0.001 | 0.050 | 0.002 | 0.112 | 0.005 |
| Yalniz ses | 0.803 | 0.803 | 0.803 | 0.803 | 0.092 | 0.092 | 0.803 | 0.813 | 0.813 | 0.600 |
| Ortalama | 0.707 | 0.761 | 0.800 | 0.808 | 0.428 | 0.233 | 0.809 | 0.796 | 0.818 | 0.463 |
| Noisy-OR | 0.835 | 0.790 | 0.766 | 0.758 | 0.360 | 0.194 | 0.811 | 0.764 | 0.810 | 0.603 |
| Ogrenilen sabit agirlik (temiz veri) | 0.795 | 0.726 | 0.793 | 0.774 | 0.306 | 0.248 | 0.750 | 0.786 | 0.780 | 0.533 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.814 | 0.761 | 0.818 | 0.792 | 0.279 | 0.227 | 0.760 | 0.812 | 0.805 | 0.567 |
| **Kaliteye duyarli agirlik (bizim)** | 0.795 | 0.764 | 0.789 | 0.796 | 0.467 | 0.376 | 0.789 | 0.779 | 0.800 | 0.645 |
| Senaryoya ozel egitilmis sabit agirlik | 0.796 | 0.754 | 0.775 | 0.823 | 0.479 | 0.215 | 0.799 | 0.763 | 0.818 | - |
| Sizinti kontrolu: skorsuz, yalniz kalite (0.5 olmali) | 0.000 | 0.000 | 0.000 | 0.000 | 0.114 | 0.150 | 0.000 | 0.000 | 0.000 | 0.091 |


## SAHA: esik temiz veride bir kez sabitlendi -> tespit orani

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.091 | 0.045 | 0.000 | 0.091 | 0.091 | 0.045 | 0.000 | 0.000 | 0.000 | 0.098 |
| Yalniz termal | 0.316 | 0.316 | 0.316 | 0.000 | 0.316 | 0.316 | 0.000 | 0.316 | 0.025 | 0.192 |
| Yalniz ses | 0.795 | 0.795 | 0.795 | 0.795 | 0.090 | 0.090 | 0.795 | 0.797 | 0.797 | 0.619 |
| Ortalama | 0.886 | 0.826 | 0.770 | 0.791 | 0.604 | 0.330 | 0.679 | 0.887 | 0.830 | 0.692 |
| Noisy-OR | 0.892 | 0.836 | 0.790 | 0.789 | 0.582 | 0.313 | 0.725 | 0.788 | 0.750 | 0.696 |
| Ogrenilen sabit agirlik (temiz veri) | 0.850 | 0.775 | 0.664 | 0.780 | 0.552 | 0.435 | 0.509 | 0.856 | 0.838 | 0.646 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.854 | 0.795 | 0.712 | 0.782 | 0.446 | 0.353 | 0.592 | 0.825 | 0.809 | 0.647 |
| **Kaliteye duyarli agirlik (bizim)** | 0.846 | 0.915 | 0.864 | 0.856 | 0.686 | 0.794 | 0.848 | 0.845 | 0.860 | 0.806 |
| Senaryoya ozel egitilmis sabit agirlik | - | - | - | - | - | - | - | - | - | - |


## SAHA: ayni sabit esikle yanlis alarm orani (hedef 0.010)

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.035 | 0.007 | 0.000 | 0.035 | 0.035 | 0.007 | 0.000 | 0.000 | 0.000 | 0.039 |
| Yalniz termal | 0.057 | 0.057 | 0.057 | 0.000 | 0.057 | 0.057 | 0.000 | 0.057 | 0.004 | 0.034 |
| Yalniz ses | 0.009 | 0.009 | 0.009 | 0.009 | 0.013 | 0.013 | 0.009 | 0.009 | 0.009 | 0.014 |
| Ortalama | 0.032 | 0.017 | 0.003 | 0.006 | 0.038 | 0.023 | 0.001 | 0.069 | 0.015 | 0.036 |
| Noisy-OR | 0.057 | 0.033 | 0.021 | 0.025 | 0.066 | 0.039 | 0.005 | 0.018 | 0.005 | 0.051 |
| Ogrenilen sabit agirlik (temiz veri) | 0.024 | 0.020 | 0.002 | 0.011 | 0.048 | 0.036 | 0.001 | 0.038 | 0.026 | 0.030 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.018 | 0.016 | 0.003 | 0.009 | 0.035 | 0.027 | 0.002 | 0.015 | 0.010 | 0.022 |
| **Kaliteye duyarli agirlik (bizim)** | 0.023 | 0.076 | 0.029 | 0.021 | 0.080 | 0.237 | 0.026 | 0.030 | 0.031 | 0.055 |
| Senaryoya ozel egitilmis sabit agirlik | - | - | - | - | - | - | - | - | - | - |
