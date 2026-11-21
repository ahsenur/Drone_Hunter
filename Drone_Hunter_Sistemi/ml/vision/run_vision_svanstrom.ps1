# Kamera modeli: Svanstrom normal kamera videolariyla yanlis alarm testi + 4 sinifli yeniden egitim.
#   powershell -ExecutionPolicy Bypass -File ml\vision\run_vision_svanstrom.ps1
#   (hizli deneme: -Every 15 -Epochs 5)
#   Daha buyuk model, veri hazirsa: -Model yolov8s.pt -Name vision_drone4s -SkipPrepare
param([string]$DataRoot = "$env:USERPROFILE\data\svanstrom", [int]$Every = 5, [int]$Epochs = 30, [int]$Imgsz = 640,
      [string]$Model = "yolov8n.pt", [string]$Name = "vision_drone4", [switch]$SkipPrepare)

$py = Join-Path $env:USERPROFILE "Documents\egitim\Scripts\python.exe"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$outDir = Join-Path $root "experiments\results\$Name"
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
$sv = Join-Path $env:USERPROFILE "data\drone_vision_svanstrom\yolo"
$pk = Join-Path $env:USERPROFILE "data\drone_vision\yolo\data.yaml"
if (-not (Test-Path $pk)) { Log "HATA: $pk yok. Once ml\vision\run_vision.ps1 ile acik drone verisini hazirlayin."; exit 1 }

Step "Kutuphaneler" @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "ultralytics", "scipy", "openpyxl")
if (-not $SkipPrepare) {
Step "Veri kontrolu (Svanstrom normal kamera)" @("ml\thermal\prepare_svanstrom_ir.py", "--sensor", "V", "--root", $DataRoot, "--inspect")
Step "YOLO formatina cevirme" @("ml\thermal\prepare_svanstrom_ir.py", "--sensor", "V", "--root", $DataRoot, "--every", "$Every")
Step "1) ESKI model (yalnizca drone) Svanstrom testinde: kus/ucak/helikopter yanlis alarmi" @("ml\detection\train_yolo.py", "--eval-only", "models\vision_drone.pt", "--data", (Join-Path $sv "data.yaml"), "--name", "vision_drone_on_svanstrom", "--skip-val", "--imgsz", "$Imgsz")
}
Step "Birlesik veri (acik drone verisi + Svanstrom)" @("ml\vision\make_combined_yaml.py")
Step "2) YENI 4 sinifli model ($Model): egitim + Svanstrom testi" @("ml\detection\train_yolo.py", "--data", (Join-Path $sv "combined.yaml"), "--name", $Name, "--model", $Model, "--epochs", "$Epochs", "--imgsz", "$Imgsz")
Step "3) YENI model eski acik test kumesinde (drone yakalamada gerileme var mi?)" @("ml\detection\train_yolo.py", "--eval-only", "models\$Name.pt", "--data", $pk, "--name", "${Name}_on_pathikg", "--skip-val", "--imgsz", "$Imgsz")
Log ""; Log "Bitti: $(Get-Date)"
