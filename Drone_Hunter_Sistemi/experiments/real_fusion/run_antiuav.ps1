# Anti-UAV (gercek esli kamera + termal) olcumu. GPU.
#   powershell -ExecutionPolicy Bypass -File experiments\real_fusion\run_antiuav.ps1
param([string]$DataRoot = "$env:USERPROFILE\data\anti_uav300", [int]$Every = 10, [int]$Limit = 0)

$py = Join-Path $env:USERPROFILE "Documents\egitim\Scripts\python.exe"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$outDir = Join-Path $root "experiments\results\real_fusion_antiuav"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$log = Join-Path $outDir "run_log.txt"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:YOLO_VERBOSE = "False"

function Log([string]$line) { Write-Host $line; Add-Content -Path $log -Value $line -Encoding UTF8 }
Set-Content -Path $log -Value "Basladi: $(Get-Date)" -Encoding UTF8
$zip = Join-Path $env:USERPROFILE "Downloads\Anti-UAV-RGBT.zip"
if (-not (Test-Path (Join-Path $DataRoot "val")) -and (Test-Path $zip)) {
    Log "Zip aciliyor (birkac dakika)..."
    New-Item -ItemType Directory -Force -Path $DataRoot | Out-Null
    tar -xf $zip -C $DataRoot
    Log "Zip acildi."
}
$ErrorActionPreference = "Continue"
& $py experiments\real_fusion\extract_scores_antiuav.py --root $DataRoot --every $Every --limit $Limit 2>&1 |
    Where-Object { "$_" -notmatch "deprecated" } | ForEach-Object { Log ("$_") }
if ($LASTEXITCODE -ne 0) { Log "HATA: basarisiz (kod $LASTEXITCODE)"; exit 1 }
Log "Bitti: $(Get-Date)"
