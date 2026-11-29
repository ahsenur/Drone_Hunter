# Gercek dedektor ciktilariyla bozulma deneyi (GPU). Sonra fuzyon analizi GPU'suz yapilir.
#   powershell -ExecutionPolicy Bypass -File experiments\real_fusion\run_real_fusion.ps1
#   (hizli deneme: -Limit 3)
param([string]$DataRoot = "$env:USERPROFILE\data\svanstrom", [int]$Every = 10, [int]$Limit = 0)

$py = Join-Path $env:USERPROFILE "Documents\egitim\Scripts\python.exe"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$outDir = Join-Path $root "experiments\results\real_fusion"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$log = Join-Path $outDir "run_log.txt"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

function Log([string]$line) { Write-Host $line; Add-Content -Path $log -Value $line -Encoding UTF8 }
Set-Content -Path $log -Value "Basladi: $(Get-Date)" -Encoding UTF8
$ErrorActionPreference = "Continue"
& $py experiments\real_fusion\extract_scores.py --root $DataRoot --every $Every --limit $Limit 2>&1 | ForEach-Object { Log ("$_") }
if ($LASTEXITCODE -ne 0) { Log "HATA: extract_scores basarisiz (kod $LASTEXITCODE)"; exit 1 }
Log "Bitti: $(Get-Date)"
