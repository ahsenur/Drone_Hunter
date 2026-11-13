# Kamera drone modeli: kurulum + indirme + hazirlama + egitim + test, tek komut.
#   powershell -ExecutionPolicy Bypass -File ml\vision\run_vision.ps1
#   (hizli deneme: -MaxTrain 5000 -Epochs 10)
param([int]$MaxTrain = 15000, [int]$Epochs = 50, [int]$Imgsz = 640)

$py = Join-Path $env:USERPROFILE "Documents\egitim\Scripts\python.exe"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$outDir = Join-Path $root "experiments\results\vision_drone"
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
Step "Kutuphaneler" @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "ultralytics", "pyarrow", "huggingface_hub")
Step "GPU kontrolu" @("-c", "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')")
$raw = Join-Path $env:USERPROFILE "data\drone_vision\raw"
if (-not (Get-ChildItem $raw -Recurse -Filter *.parquet -ErrorAction SilentlyContinue)) {
    Step "Indirme (~4.7 GB)" @("ml\vision\prepare_vision.py", "--download", "--inspect")
} else { Step "Veri kontrolu" @("ml\vision\prepare_vision.py", "--inspect") }
Step "YOLO formatina cevirme" @("ml\vision\prepare_vision.py", "--max-train", "$MaxTrain")
$yaml = Join-Path $env:USERPROFILE "data\drone_vision\yolo\data.yaml"
Step "Egitim + test" @("ml\detection\train_yolo.py", "--data", $yaml, "--name", "vision_drone", "--epochs", "$Epochs", "--imgsz", "$Imgsz")
Log "Bitti: $(Get-Date)"
