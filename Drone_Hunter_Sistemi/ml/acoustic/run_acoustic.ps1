# Akustik model: kurulum + veri hazirlama + egitim, tek komut.
# Calistirma (PowerShell):
#   powershell -ExecutionPolicy Bypass -File ml\acoustic\run_acoustic.ps1
# Cikti kaydi: experiments\results\acoustic\run_log.txt

$py = Join-Path $env:USERPROFILE "Documents\egitim\Scripts\python.exe"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$outDir = Join-Path $root "experiments\results\acoustic"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$log = Join-Path $outDir "run_log.txt"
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

# Indirilen DADS parcalarini veri klasorune tasi (ayni diskte aninda olur)
$dads = Join-Path $env:USERPROFILE "data\dads"
New-Item -ItemType Directory -Force -Path $dads | Out-Null
Get-ChildItem (Join-Path $env:USERPROFILE "Downloads") -Filter "train-000*-of-00039.parquet" -ErrorAction SilentlyContinue |
    ForEach-Object { Move-Item -Force $_.FullName (Join-Path $dads $_.Name); Log "tasindi: $($_.Name)" }

Step "Kutuphane kurulumu" @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "pyarrow", "scipy")
Step "Veri kontrolu" @("ml\acoustic\prepare_audio.py", "--inspect")
Step "Veri hazirlama" @("ml\acoustic\prepare_audio.py")
Step "Egitim" @("ml\acoustic\train_acoustic.py")
Log "Bitti: $(Get-Date)"
