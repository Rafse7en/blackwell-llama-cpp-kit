<#
.SYNOPSIS
    Sustained thermal, power, P-state, and nvlddmkm stability soak test for RTX 5060 Ti eGPU.
    Runs continuous llama-bench decode waves on Muse-Glimmer 30B IQ2_M (or any model),
    logging clocks, P-state, temperature, power draw, throughput, and nvlddmkm events every cycle.
    Aborts safely if GPU temp exceeds MaxTempC or any nvlddmkm driver error occurs.
.EXAMPLE
    .\scripts\soak_test.ps1 -Minutes 30
    .\scripts\soak_test.ps1 -Minutes 60 -MaxTempC 83
#>
param(
    [int]$Minutes = 30,
    [string]$Model = "<PATH_TO_YOUR_MODEL.gguf>",
    [int]$TokensPerWave = 512,
    [int]$MaxTempC = 85,
    [string]$LogFile = ""
)

$ErrorActionPreference = "Continue"
$BenchExe = Join-Path $PSScriptRoot "..\build\bin\llama-bench.exe"
if (-not $LogFile) {
    $LogFile = Join-Path $PSScriptRoot ("..\soak_log_{0}.csv" -f (Get-Date -Format "yyyyMMdd_HHmmss"))
}

if (-not (Test-Path $BenchExe)) { Write-Error "llama-bench.exe not found at $BenchExe"; exit 1 }
if (-not (Test-Path $Model))    { Write-Error "Model not found at $Model"; exit 1 }

$tStart = Get-Date
$tEnd   = $tStart.AddMinutes($Minutes)
$wave   = 0
$minTps = [double]::MaxValue
$maxTps = 0.0
$maxTemp = 0.0
$maxPwr  = 0.0

"timestamp,wave,elapsed_min,tg_tps,pstate,mem_mhz,gr_mhz,temp_c,power_w,nvlddmkm_events" | Out-File -FilePath $LogFile -Encoding utf8

Write-Host "=== RTX 5060 Ti (sm_120a) Sustained Soak Test ===" -ForegroundColor Cyan
Write-Host ("Model     : {0}" -f (Split-Path $Model -Leaf))
Write-Host ("Duration  : {0} min (until {1}) | Max Temp Cutoff: {2} C" -f $Minutes, $tEnd.ToString("HH:mm:ss"), $MaxTempC)
Write-Host ("CSV Log   : {0}" -f $LogFile)
Write-Host ""
Write-Host ("{0,-8} | {1,4} | {2,6} | {3,10} | {4,4} | {5,7} | {6,7} | {7,6} | {8,7} | {9,6}" -f "Time", "Wave", "Elap", "Decode", "PSt", "MemMHz", "GrMHz", "TempC", "PowerW", "nvErr")
Write-Host ("-" * 90)

while ((Get-Date) -lt $tEnd) {
    $wave++
    $raw = (& $BenchExe -m $Model -ngl 99 -fa 1 -p 0 -n $TokensPerWave -r 1 -o json 2>$null) -join "`n"
    $exitCode = $LASTEXITCODE
    $telem = (& nvidia-smi --query-gpu=pstate,clocks.mem,clocks.gr,temperature.gpu,power.draw --format=csv,noheader,nounits 2>$null).Trim()
    $parts = $telem -split ",\s*"
    $pstate = if ($parts.Count -ge 1) { $parts[0] } else { "?" }
    $memMhz = if ($parts.Count -ge 2) { $parts[1] } else { "0" }
    $grMhz  = if ($parts.Count -ge 3) { $parts[2] } else { "0" }
    $tempC  = if ($parts.Count -ge 4) { [double]$parts[3] } else { 0.0 }
    $pwrW   = if ($parts.Count -ge 5) { [double]$parts[4] } else { 0.0 }

    $nvErrs = Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; StartTime=$tStart} -ErrorAction SilentlyContinue
    $nvCount = if ($nvErrs) { $nvErrs.Count } else { 0 }

    $tps = 0.0
    if ($exitCode -eq 0 -and $raw) {
        try {
            $rows = $raw | ConvertFrom-Json
            $tgRow = $rows | Where-Object { $_.n_gen -eq $TokensPerWave } | Select-Object -First 1
            if ($tgRow) { $tps = [double]$tgRow.avg_ts }
        } catch {}
    }

    $elap = ((Get-Date) - $tStart).TotalMinutes
    $nowStr = (Get-Date).ToString("HH:mm:ss")
    if ($tps -gt 0) {
        if ($tps -lt $minTps) { $minTps = $tps }
        if ($tps -gt $maxTps) { $maxTps = $tps }
    }
    if ($tempC -gt $maxTemp) { $maxTemp = $tempC }
    if ($pwrW  -gt $maxPwr)  { $maxPwr  = $pwrW }

    Write-Host ("{0,-8} | {1,4} | {2,5:N1}m | {3,6:N2} t/s | {4,4} | {5,7} | {6,7} | {7,5:N1}C | {8,6:N1}W | {9,6}" -f $nowStr, $wave, $elap, $tps, $pstate, $memMhz, $grMhz, $tempC, $pwrW, $nvCount)
    ("{0},{1},{2:N2},{3:N2},{4},{5},{6},{7:N1},{8:N1},{9}" -f (Get-Date -Format "o"), $wave, $elap, $tps, $pstate, $memMhz, $grMhz, $tempC, $pwrW, $nvCount) | Out-File -FilePath $LogFile -Append -Encoding utf8

    if ($exitCode -ne 0) {
        Write-Host "ABORT: llama-bench exited with code $exitCode!" -ForegroundColor Red
        exit 1
    }
    if ($nvCount -gt 0) {
        Write-Host "ABORT: Detected $nvCount nvlddmkm driver event(s) during soak test!" -ForegroundColor Red
        exit 1
    }
    if ($tempC -ge $MaxTempC) {
        Write-Host "ABORT: GPU temperature ($tempC C) reached safety cutoff ($MaxTempC C)!" -ForegroundColor Red
        exit 1
    }
}

Write-Host ""
Write-Host "=== SOAK TEST PASSED ===" -ForegroundColor Green
Write-Host ("Waves: {0} | Decode range: {1:N2} - {2:N2} tok/s | Peak Temp: {3:N1} C | Peak Power: {4:N1} W | nvlddmkm: 0" -f $wave, $minTps, $maxTps, $maxTemp, $maxPwr)
Write-Host ("Full telemetry log: {0}" -f $LogFile)
exit 0

