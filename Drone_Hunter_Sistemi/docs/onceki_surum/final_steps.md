# Son Adimlar

## 1. Radar projesini degistirmeyin

WSL icindeki radar/ROS2 projesine hic dokunmayin.

## 2. Observer bu tarafta hazir

Observer burada:

- `src/integration/observer/`
- `data/integration/radar_observer_config.json`
- `scripts/start_radar_observer.ps1`

## 3. Simdilik sadece su dosyayi kullanacaksiniz

Observer varsayilan olarak bu dosyayi izler:

- `data/integration/radar_output.log`

## 4. Son kisim

DroneHunter klasorunde PowerShell acin ve su komutu calistirin:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_radar_observer.ps1
```

Bu komut observer'i baslatir.

## 5. Observer event bulursa

Kayitlar buraya dusecek:

- `data/integration/records/`
