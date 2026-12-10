# Frozen ODA launcher — official tela serve production line (AnyFlow2 4-step).
# Verified config V4 (2026-12-10): warm-cache e2e 101.2s / engine 100.0s (R3 PASS vs Debian 108s).
# Usage: powershell -NoProfile -File serve_start_oda.ps1   (idempotent: reuses a healthy serve on :8765)
$ErrorActionPreference = 'Stop'
$TelaBin    = 'D:\AI-Design\tela-official\app\bin\tela.exe'
$Preset     = 'D:\AI-Design\tela-official\runs\preset_anyflow2_local.txt'
$Log        = 'D:\AI-Design\tela-official\bakeoff\serve.log'
$Port       = 8765
$TelaModels = 'D:\Comfy-Desktop\ComfyUI-Shared\models'
$CudaBin    = 'D:\Comfy-Desktop\ComfyUI-Shared\cuda\v13.3\bin'

# reuse if already healthy (empty body + 200 is OK)
try {
    $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5 -UseBasicParsing
    if ($r.StatusCode -eq 200) { Write-Host "serve already healthy on :$Port"; exit 0 }
} catch { }

$env:PATH        = "$CudaBin;" + $env:PATH
$env:TELA_MODELS = $TelaModels
$Flags = "serve --port $Port --preset `"$Preset`" --preload-codecs on --ref-cache dna --qkv-chunk off --vram-budget 16gb"

$p = Start-Process -FilePath $TelaBin -ArgumentList $Flags `
    -RedirectStandardOutput $Log -RedirectStandardError "$Log.err" `
    -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 3
if ($p.HasExited) { Write-Host "serve exited rc=$($p.ExitCode) — see $Log"; exit 1 }
Write-Host "tela serve started pid=$($p.Id) log=$Log"
# wait for ready (cold ~75s, warm OS cache ~30s)
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 5
    $line = Select-String -Path $Log -Pattern 'ready_s=' -SimpleMatch -ErrorAction SilentlyContinue
    if ($line) { Write-Host ($line.Line.Trim()); exit 0 }
}
Write-Host "WARN: not ready after 300s — inspect $Log"; exit 2