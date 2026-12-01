# Orchestrator Demo

Bu demo dosyasi mevcut `main.py` dosyasini degistirmez.

## Ne Yapar

- kameradan goruntu alir
- radar logunu okur
- akustik analiz yapar
- hepsini `research_core` pipeline icinde birlestirir
- istenirse STM32'ye komut yollar

## Baslatma

```powershell
powershell -ExecutionPolicy Bypass -File "C:\Users\ahsenur\Documents\DroneHunter\scripts\run_orchestrator_demo.ps1"
```

## STM32 kullanmak icin

`config/research/orchestrator_config.json` icinde:

- `stm32.enabled` -> `true`
- `stm32.port` -> kartinizin COM portu
