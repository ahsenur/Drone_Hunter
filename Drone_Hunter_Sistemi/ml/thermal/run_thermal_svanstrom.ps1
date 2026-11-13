# Termal drone modeli (Svanstrom IR videolari, 4 sinif): hazirlama + egitim + test.
#   powershell -ExecutionPolicy Bypass -File ml\thermal\run_thermal_svanstrom.ps1
#   (hizli deneme: -Every 15 -Epochs 10)
param([string]$DataRoot = "$env:USERPROFILE\data\svanstrom", [int]$Every = 5, [int]$Epochs = 50, [int]$Imgsz = 640)

$py = Join-Path $env:USERPROFILE "Documents\egitim\Scripts\python.exe"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$outDir = Join-Path $root "experiments\results\thermal_drone"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$log = Join-Path $outDir "run_log.txt"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

function Log([string]$line) { Write-Host $line; Add-Content -Path $log -Value $line -Encoding UTF8 }
function Step([string]$title, [string[]]$pyArgs) {
    Log ""; Log "===== $title ====="
    $ErrorActionPreference = "Continue"
    & $py @pyArgs 2>&1 | ForEach-Object { Log ("$_") }
    if ($LASTEXITCODE -ne 0) { Log "HATA: '$title' basarisiz (kod $LASTEXITCODE)"; exit 1 }
}

Set-Content -Path $log -Value "Basladi: $(Get-Date)" -Encoding UTF8
Step "Kutuphaneler" @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "ultralytics", "scipy", "openpyxl")
Step "Veri kontrolu" @("ml\thermal\prepare_svanstrom_ir.py", "--root", $DataRoot, "--inspect")
Step "YOLO formatina cevirme" @("ml\thermal\prepare_svanstrom_ir.py", "--root", $DataRoot, "--every", "$Every")
$yaml = Join-Path $env:USERPROFILE "data\drone_thermal_svanstrom\yolo\data.yaml"
Step "Egitim + test" @("ml\detection\train_yolo.py", "--data", $yaml, "--name", "thermal_drone", "--epochs", "$Epochs", "--imgsz", "$Imgsz")
Log "Bitti: $(Get-Date)"
