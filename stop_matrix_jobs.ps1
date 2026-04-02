#Requires -Version 5.1
<#
  Stop currently running matrix training/eval python processes.
#>

Write-Host "Stopping foreground run: press Ctrl+C in active terminal if needed."

$targets = Get-CimInstance Win32_Process -Filter "name='python.exe'" |
    Where-Object {
        $_.CommandLine -like "*run_matrix_*" -or
        $_.CommandLine -like "*train_upgrade_experiments.py*" -or
        $_.CommandLine -like "*ultralytics*"
    }

if (-not $targets) {
    Write-Host "No matching python processes found."
    exit 0
}

$targets | Select-Object ProcessId, CommandLine | Format-Table -AutoSize
$targets | ForEach-Object {
    try {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop
        Write-Host "Stopped PID $($_.ProcessId)"
    } catch {
        Write-Host "Failed to stop PID $($_.ProcessId): $_"
    }
}

Get-Job -ErrorAction SilentlyContinue | Stop-Job -ErrorAction SilentlyContinue
Get-Job -ErrorAction SilentlyContinue | Remove-Job -ErrorAction SilentlyContinue
Write-Host "Done."
