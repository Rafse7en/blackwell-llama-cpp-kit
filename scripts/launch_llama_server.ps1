<#
.SYNOPSIS
    1-Click Launcher for the custom Blackwell sm_120a (CUDA 13.5) llama-server.exe.
    Scans your LM Studio model folder (or accepts -Model directly), launches llama-server
    with optimal Blackwell flags (-ngl 99 -fa on), and exposes an OpenAI-compatible API + Web UI.
#>
param(
    [string]$Model = "",
    [int]$Port = 8080,
    [int]$ContextSize = 8192,
    [string]$HostAddr = "127.0.0.1",
    [string]$DraftModel = ""
)

$ErrorActionPreference = "Stop"
$ServerExe = Join-Path $PSScriptRoot "..\build\bin\llama-server.exe"
$ModelsRoot = Join-Path $env:USERPROFILE ".lmstudio\models"

if (-not (Test-Path $ServerExe)) {
    Write-Host "ERROR: llama-server.exe not found at $ServerExe" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

if (-not $Model) {
    Write-Host "=== RTX 5060 Ti (sm_120a / CUDA 13.5) Custom llama-server Launcher ===" -ForegroundColor Cyan
    $models = Get-ChildItem -Path $ModelsRoot -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch "mmproj" } |
        Sort-Object Length -Descending

    if (-not $models -or $models.Count -eq 0) {
        $Model = Read-Host "No GGUF models found under $ModelsRoot. Enter full path to .gguf"
    } else {
        Write-Host ""
        for ($i = 0; $i -lt $models.Count; $i++) {
            $gb = [math]::Round($models[$i].Length / 1GB, 2)
            Write-Host ("  [{0,2}] {1,-65} ({2,5:N2} GiB)" -f ($i + 1), $models[$i].Name, $gb)
        }
        Write-Host ""
        $pick = Read-Host "Select model number [1-$($models.Count)] (default 1)"
        if ([string]::IsNullOrWhiteSpace($pick)) { $pick = "1" }
        $idx = [int]$pick - 1
        if ($idx -lt 0 -or $idx -ge $models.Count) {
            Write-Host "Invalid selection." -ForegroundColor Red
            exit 1
        }
        $Model = $models[$idx].FullName

        # Auto-detect matching DFlash / draft model in the same folder
        if (-not $DraftModel) {
            $modelDir = Split-Path $Model -Parent
            $draftCand = Get-ChildItem -Path $modelDir -Filter "*.gguf" -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -ne $Model -and $_.Name -match "dflash|dspark|draft" } |
                Sort-Object Length -Descending | Select-Object -First 1
            if ($draftCand) {
                $useDraft = Read-Host ("Found matching draft model '{0}'. Enable speculative decoding? [Y/n]" -f $draftCand.Name)
                if ([string]::IsNullOrWhiteSpace($useDraft) -or $useDraft -match "^[Yy]") {
                    $DraftModel = $draftCand.FullName
                }
            }
        }
    }
}

$argsList = @(
    "-m", $Model,
    "-ngl", "99",
    "-fa", "on",
    "-c", $ContextSize.ToString(),
    "--host", $HostAddr,
    "--port", $Port.ToString()
)

if ($DraftModel -and (Test-Path $DraftModel)) {
    $argsList += @("-md", $DraftModel, "-ngld", "99")
}

Write-Host ""
Write-Host ("Launching : {0}" -f (Split-Path $Model -Leaf)) -ForegroundColor Green
Write-Host ("Web UI    : http://{0}:{1}" -f $HostAddr, $Port) -ForegroundColor Cyan
Write-Host ("API Base  : http://{0}:{1}/v1" -f $HostAddr, $Port) -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop the server." -ForegroundColor DarkGray
Write-Host ""

& $ServerExe @argsList

