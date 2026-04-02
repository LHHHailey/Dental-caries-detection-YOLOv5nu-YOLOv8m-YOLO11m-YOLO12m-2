#Requires -Version 5.1
<#
  Stage-based runner for matrix experiment workflow.

  Examples:
    .\run_matrix_blocks.ps1 -Stage B -Device 0
    .\run_matrix_blocks.ps1 -Stage C -Device 0 -Epochs 100
    .\run_matrix_blocks.ps1 -Stage D -Device 0
    .\run_matrix_blocks.ps1 -Stage E -Device 0
    .\run_matrix_blocks.ps1 -Stage ALL -Device 0 -Epochs 100
#>
param(
    [ValidateSet("B", "C", "D", "E", "ALL")]
    [string]$Stage = "ALL",
    [string]$ProjectRoot = $PSScriptRoot,
    [string]$Device = "0",
    [int]$Epochs = 100,
    [string]$DataYaml = "yolo_dataset\data.yaml"
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $ProjectRoot

# In PowerShell 7+, native stderr can be promoted to terminating errors when
# ErrorActionPreference is Stop. Disable that behavior for Python logs.
$global:PSNativeCommandUseErrorActionPreference = $false

$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = Join-Path $ProjectRoot "logs"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir "matrix_blocks_$ts.log"

function Log([string]$m) { "$(Get-Date -Format o) $m" | Tee-Object -FilePath $log -Append }

if (-not (Test-Path $DataYaml)) {
    Log "ERROR: $DataYaml not found"
    exit 1
}

$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:128"
Log "PYTORCH_CUDA_ALLOC_CONF=$env:PYTORCH_CUDA_ALLOC_CONF"

function RunPython([string[]]$pyArgs) {
    Log "python $($pyArgs -join ' ')"
    & python @pyArgs 2>&1 | ForEach-Object { Log $_ }
    if ($LASTEXITCODE -ne 0) {
        Log "ERROR: command failed, exit=$LASTEXITCODE"
        exit $LASTEXITCODE
    }
}

if ($Stage -eq "B" -or $Stage -eq "ALL") {
    RunPython -pyArgs @("run_matrix_train.py", "--mode", "smoke", "--data", $DataYaml, "--device", $Device)
}

if ($Stage -eq "C" -or $Stage -eq "ALL") {
    RunPython -pyArgs @("run_matrix_train.py", "--mode", "full", "--data", $DataYaml, "--device", $Device, "--epochs", "$Epochs", "--plots")
}

if ($Stage -eq "D" -or $Stage -eq "ALL") {
    RunPython -pyArgs @(
        "run_matrix_eval.py",
        "--data", $DataYaml,
        "--train-project", "runs/matrix_full",
        "--eval-project", "runs/matrix_full_test",
        "--device", $Device,
        "--imgsz", "896",
        "--batch", "4"
    )
}

if ($Stage -eq "E" -or $Stage -eq "ALL") {
    # --all: error analysis for every ok cell in the matrix (12 folders under analysis/)
    RunPython -pyArgs @(
        "run_matrix_error_analysis.py",
        "--all",
        "--summary", "runs/matrix_full_test/_logs/summary_matrix_test.json",
        "--data", $DataYaml,
        "--device", $Device,
        "--train-project", "runs/matrix_full",
        "--metric", "map50"
    )
}

Log "Done. Log: $log"
