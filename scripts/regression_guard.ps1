<#
.SYNOPSIS
    Regression guard for RTX 5060 Ti (sm_120a) custom llama.cpp build.
    Runs llama-bench (pp512 + tg64) on Relic-Y2K 20B IQ4_XS and fails (exit 1)
    if effective GDDR7 bandwidth drops below 95% of the 429.9 GB/s roofline,
    or if any nvlddmkm driver errors occur during the run.
#>
param(
    [string]$Model = "<PATH_TO_YOUR_MODEL.gguf>",
    [double]$RooflineGBs = 429.9,
    [double]$MinRooflinePct = 95.0,
    [double]$MinPP512 = 1500.0,
    [int]$Reps = 3
)

$ErrorActionPreference = "Stop"
$BenchExe = Join-Path $PSScriptRoot "..\build\bin\llama-bench.exe"

if (-not (Test-Path $BenchExe)) {
    Write-Error "FAIL: llama-bench.exe not found at $BenchExe"
    exit 1
}
if (-not (Test-Path $Model)) {
    Write-Error "FAIL: Model not found at $Model"
    exit 1
}

$modelBytes = (Get-Item $Model).Length
$modelGB = $modelBytes / 1e9
$minBW = $RooflineGBs * ($MinRooflinePct / 100.0)
$tStart = Get-Date

Write-Host "=== Blackwell sm_120a Regression Guard ===" -ForegroundColor Cyan
Write-Host ("Model     : {0} ({1:N2} GB)" -f (Split-Path $Model -Leaf), $modelGB)
Write-Host ("Roofline  : {0:N1} GB/s | Gate: >= {1:N1}% ({2:N1} GB/s) | pp512 >= {3:N0} tok/s" -f $RooflineGBs, $MinRooflinePct, $minBW, $MinPP512)

# Capture GPU telemetry before run
$gpuInfo = & nvidia-smi --query-gpu=name,driver_version,pstate,power.limit,temperature.gpu --format=csv,noheader 2>&1
Write-Host "GPU       : $gpuInfo"

$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$raw = (& $BenchExe -m $Model -ngl 99 -fa 1 -p 512 -n 64 -r $Reps -o json 2>$null) -join "`n"
$benchExit = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
if ($benchExit -ne 0 -or -not $raw) {
    Write-Error "FAIL: llama-bench exited with code $benchExit"
    exit 1
}

$rows = $raw | ConvertFrom-Json
$ppRow = $rows | Where-Object { $_.n_prompt -eq 512 -and $_.n_gen -eq 0 } | Select-Object -First 1
$tgRow = $rows | Where-Object { $_.n_gen -eq 64 -and $_.n_prompt -eq 0 } | Select-Object -First 1

if (-not $tgRow -or -not $ppRow) {
    Write-Error "FAIL: Could not parse pp512/tg64 rows from llama-bench JSON output."
    exit 1
}

$ppTps = [double]$ppRow.avg_ts
$tgTps = [double]$tgRow.avg_ts
$tgStd = [double]$tgRow.stddev_ts
$effBW = $modelGB * $tgTps
$pctRoof = ($effBW / $RooflineGBs) * 100.0

# Check for any nvlddmkm events during the run
$nvErrs = Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; StartTime=$tStart} -ErrorAction SilentlyContinue
$nvCount = if ($nvErrs) { $nvErrs.Count } else { 0 }

Write-Host ""
Write-Host ("pp512     : {0:N2} tok/s" -f $ppTps)
Write-Host ("tg64      : {0:N2} +- {1:N2} tok/s" -f $tgTps, $tgStd)
Write-Host ("Eff. BW   : {0:N2} GB/s ({1:N2}% of {2:N1} GB/s roofline)" -f $effBW, $pctRoof, $RooflineGBs)
Write-Host ("nvlddmkm  : {0} events during run" -f $nvCount)

$failed = $false
if ($pctRoof -lt $MinRooflinePct) {
    Write-Host ("FAIL: Bandwidth {0:N2}% is below {1:N1}% gate! Check GPU P-state (P0 vs P1) or recent kernel edits." -f $pctRoof, $MinRooflinePct) -ForegroundColor Red
    $failed = $true
}
if ($ppTps -lt $MinPP512) {
    Write-Host ("FAIL: pp512 {0:N2} tok/s is below {1:N0} tok/s gate!" -f $ppTps, $MinPP512) -ForegroundColor Red
    $failed = $true
}
if ($nvCount -gt 0) {
    Write-Host ("FAIL: Detected {0} nvlddmkm driver event(s) during benchmark!" -f $nvCount) -ForegroundColor Red
    $failed = $true
}

if ($failed) { exit 1 }

Write-Host "PASS: Blackwell sm_120a performance & stability verified." -ForegroundColor Green
exit 0

