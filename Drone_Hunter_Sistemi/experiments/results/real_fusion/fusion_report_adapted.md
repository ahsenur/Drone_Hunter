# Gercek dedektor ciktilariyla fuzyon (ses modeli: adapted)

Degerler 10 rastgele sanal eslestirmenin ortalamasi. Senaryo adlarindaki sayi bozulma seviyesi (3 = en agir).

## AUC

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.798 | 0.675 | 0.525 | 0.798 | 0.798 | 0.675 | 0.525 | 0.500 | 0.500 | 0.666 |
| Yalniz termal | 0.695 | 0.695 | 0.695 | 0.508 | 0.695 | 0.695 | 0.508 | 0.698 | 0.666 | 0.619 |
| Yalniz ses | 0.978 | 0.978 | 0.978 | 0.978 | 0.771 | 0.771 | 0.978 | 0.978 | 0.978 | 0.941 |
| Ortalama | 0.962 | 0.958 | 0.965 | 0.971 | 0.823 | 0.779 | 0.969 | 0.967 | 0.968 | 0.910 |
| Noisy-OR | 0.963 | 0.959 | 0.964 | 0.969 | 0.817 | 0.775 | 0.969 | 0.966 | 0.968 | 0.911 |
| Ogrenilen sabit agirlik (temiz veri) | 0.974 | 0.960 | 0.971 | 0.977 | 0.849 | 0.789 | 0.966 | 0.972 | 0.973 | 0.922 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.980 | 0.971 | 0.976 | 0.980 | 0.854 | 0.804 | 0.971 | 0.976 | 0.977 | 0.935 |
| **Kaliteye duyarli agirlik (bizim)** | 0.977 | 0.971 | 0.974 | 0.983 | 0.821 | 0.747 | 0.974 | 0.975 | 0.978 | 0.939 |
| Senaryoya ozel egitilmis sabit agirlik | 0.972 | 0.968 | 0.970 | 0.982 | 0.817 | 0.767 | 0.975 | 0.968 | 0.979 | - |
| Sizinti kontrolu: skorsuz, yalniz kalite (0.5 olmali) | 0.500 | 0.503 | 0.503 | 0.504 | 0.500 | 0.500 | 0.504 | 0.500 | 0.503 | 0.495 |


## Tespit orani, yanlis alarm %1'de (her senaryoda en iyi esik)

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.017 | 0.063 | 0.052 | 0.017 | 0.017 | 0.063 | 0.052 | 0.000 | 0.000 | 0.026 |
| Yalniz termal | 0.002 | 0.002 | 0.002 | 0.051 | 0.002 | 0.002 | 0.051 | 0.002 | 0.110 | 0.004 |
| Yalniz ses | 0.805 | 0.805 | 0.805 | 0.805 | 0.089 | 0.089 | 0.805 | 0.823 | 0.823 | 0.613 |
| Ortalama | 0.678 | 0.773 | 0.796 | 0.802 | 0.340 | 0.229 | 0.803 | 0.800 | 0.827 | 0.473 |
| Noisy-OR | 0.825 | 0.787 | 0.762 | 0.753 | 0.296 | 0.188 | 0.804 | 0.768 | 0.817 | 0.605 |
| Ogrenilen sabit agirlik (temiz veri) | 0.784 | 0.717 | 0.774 | 0.763 | 0.284 | 0.229 | 0.734 | 0.778 | 0.778 | 0.545 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.810 | 0.754 | 0.807 | 0.789 | 0.247 | 0.209 | 0.755 | 0.816 | 0.812 | 0.588 |
| **Kaliteye duyarli agirlik (bizim)** | 0.802 | 0.778 | 0.796 | 0.822 | 0.373 | 0.210 | 0.792 | 0.801 | 0.824 | 0.622 |
| Senaryoya ozel egitilmis sabit agirlik | 0.778 | 0.760 | 0.769 | 0.813 | 0.396 | 0.192 | 0.789 | 0.755 | 0.821 | - |
| Sizinti kontrolu: skorsuz, yalniz kalite (0.5 olmali) | 0.000 | 0.009 | 0.010 | 0.010 | 0.011 | 0.011 | 0.011 | 0.000 | 0.009 | 0.011 |


## SAHA: esik temiz veride bir kez sabitlendi -> tespit orani

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.093 | 0.045 | 0.000 | 0.093 | 0.093 | 0.045 | 0.000 | 0.000 | 0.000 | 0.096 |
| Yalniz termal | 0.315 | 0.315 | 0.315 | 0.000 | 0.315 | 0.315 | 0.000 | 0.315 | 0.025 | 0.188 |
| Yalniz ses | 0.794 | 0.794 | 0.794 | 0.794 | 0.086 | 0.086 | 0.794 | 0.803 | 0.803 | 0.621 |
| Ortalama | 0.876 | 0.812 | 0.756 | 0.780 | 0.585 | 0.297 | 0.659 | 0.882 | 0.831 | 0.675 |
| Noisy-OR | 0.884 | 0.826 | 0.778 | 0.784 | 0.565 | 0.292 | 0.715 | 0.785 | 0.747 | 0.685 |
| Ogrenilen sabit agirlik (temiz veri) | 0.838 | 0.770 | 0.664 | 0.760 | 0.519 | 0.412 | 0.506 | 0.846 | 0.825 | 0.634 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.856 | 0.801 | 0.718 | 0.783 | 0.437 | 0.342 | 0.600 | 0.839 | 0.823 | 0.650 |
| **Kaliteye duyarli agirlik (bizim)** | 0.841 | 0.838 | 0.816 | 0.852 | 0.642 | 0.592 | 0.802 | 0.834 | 0.857 | 0.713 |
| Senaryoya ozel egitilmis sabit agirlik | - | - | - | - | - | - | - | - | - | - |


## SAHA: ayni sabit esikle yanlis alarm orani (hedef 0.010)

| Yontem | temiz | sis-3 | gece-3 | termal-kontrast-3 | ruzgar-3 | sis+ruzgar-3 | gece+termal-kontrast-3 | kamera-yok | kamera-yok+termal-kontrast-2 | karisik |
|---|---|---|---|---|---|---|---|---|---|---|
| Yalniz kamera | 0.040 | 0.009 | 0.000 | 0.040 | 0.040 | 0.009 | 0.000 | 0.000 | 0.000 | 0.036 |
| Yalniz termal | 0.059 | 0.059 | 0.059 | 0.000 | 0.059 | 0.059 | 0.000 | 0.055 | 0.004 | 0.035 |
| Yalniz ses | 0.010 | 0.010 | 0.010 | 0.010 | 0.012 | 0.012 | 0.010 | 0.009 | 0.009 | 0.011 |
| Ortalama | 0.031 | 0.016 | 0.004 | 0.004 | 0.037 | 0.020 | 0.001 | 0.058 | 0.012 | 0.027 |
| Noisy-OR | 0.057 | 0.028 | 0.017 | 0.027 | 0.064 | 0.033 | 0.005 | 0.017 | 0.005 | 0.041 |
| Ogrenilen sabit agirlik (temiz veri) | 0.022 | 0.020 | 0.004 | 0.009 | 0.046 | 0.035 | 0.001 | 0.031 | 0.021 | 0.024 |
| Ogrenilen sabit agirlik (bozuk veri) | 0.018 | 0.017 | 0.004 | 0.009 | 0.037 | 0.028 | 0.003 | 0.021 | 0.015 | 0.020 |
| **Kaliteye duyarli agirlik (bizim)** | 0.019 | 0.025 | 0.014 | 0.016 | 0.098 | 0.129 | 0.011 | 0.020 | 0.019 | 0.033 |
| Senaryoya ozel egitilmis sabit agirlik | - | - | - | - | - | - | - | - | - | - |
