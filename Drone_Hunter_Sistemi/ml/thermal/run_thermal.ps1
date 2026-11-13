# Termal drone modeli: hazirlama + egitim + test.
# Once Anti-UAV300'u indirip acin (bkz. README, "Termal drone modeli").
#   powershell -ExecutionPolicy Bypass -File ml\thermal\run_thermal.ps1 -DataRoot "$env:USERPROFILE\data\anti_uav"
param([Parameter(Mandatory = $true)][string]$DataRoot, [int]$Every = 5, [int]$Epochs = 50, [int]$Imgsz = 640)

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
Step "Kutuphaneler" @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "ultralytics")
Step "Veri kontrolu" @("ml\thermal\prepare_thermal.py", "--root", $DataRoot, "--inspect")
Step "YOLO formatina cevirme" @("ml\thermal\prepare_thermal.py", "--root", $DataRoot, "--every", "$Every")
$yaml = Join-Path $env:USERPROFILE "data\drone_thermal\yolo\data.yaml"
Step "Egitim + test" @("ml\detection\train_yolo.py", "--data", $yaml, "--name", "thermal_drone", "--epochs", "$Epochs", "--imgsz", "$Imgsz")
Log "Bitti: $(Get-Date)"
