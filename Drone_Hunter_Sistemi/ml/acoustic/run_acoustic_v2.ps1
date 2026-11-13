# Akustik model iyilestirme deneyleri (veri hazirligi run_acoustic.ps1 ile yapilmis olmali).
# Calistirma (PowerShell):
#   powershell -ExecutionPolicy Bypass -File ml\acoustic\run_acoustic_v2.ps1
# Cikti kaydi: experiments\results\acoustic\run_log_v2.txt

$py = Join-Path $env:USERPROFILE "Documents\egitim\Scripts\python.exe"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$outDir = Join-Path $root "experiments\results\acoustic"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$log = Join-Path $outDir "run_log_v2.txt"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

function Log([string]$line) {
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding UTF8
}

function Step([string]$title, [string[]]$pyArgs) {
    Log ""
    Log "===== $title ====="
    # Windows PowerShell 5.1 stderr satirlarini (uyarilar dahil) hata sayar; bu yuzden
    # hata durumu yalnizca programin cikis koduna gore belirlenir.
    $ErrorActionPreference = "Continue"
    & $py @pyArgs 2>&1 | ForEach-Object { Log ("$_") }
    $code = $LASTEXITCODE
    if ($code -ne 0) { Log "HATA: '$title' basarisiz (kod $code)"; exit 1 }
}

Set-Content -Path $log -Value "Basladi: $(Get-Date)" -Encoding UTF8

Step "Temel model (CMN)" @("ml\acoustic\train_acoustic.py", "--tag", "base", "--frontend", "cmn")
Step "PCEN + EQ artirma" @("ml\acoustic\train_acoustic.py", "--tag", "pcen_eq", "--frontend", "pcen", "--eq-aug")
Step "Uyarlama: temel" @("ml\acoustic\adapt_acoustic.py", "--tag", "base")
Step "Uyarlama: PCEN + EQ" @("ml\acoustic\adapt_acoustic.py", "--tag", "pcen_eq")
Step "Karsilastirma tablosu" @("ml\acoustic\compare_results.py")
Log "Bitti: $(Get-Date)"
