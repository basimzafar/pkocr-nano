# Type the held-out test lines: starts the labelling tool in WSL and opens it in Edge.
#
#   powershell -ExecutionPolicy Bypass -File scripts\label_test_pages.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\label_test_pages.ps1 -Split finetune
#
# Everything stays on E: the lines go to data\test (or data\real\finetune_lines), and Edge runs with
# its own profile and cache in .edge_labelling (gitignored), not in your normal profile on C:.
# This window shows a progress line after every saved line. Ctrl+C here stops the tool; close the
# Edge window too. Everything is saved as you type, so you can stop and restart at any time.

param([ValidateSet("test", "finetune")][string]$Split = "test", [int]$Port = 8765)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$wslRepo = "/mnt/" + $repo.Substring(0, 1).ToLower() + ($repo.Substring(2) -replace "\\", "/")
$profileDir = Join-Path $repo ".edge_labelling"
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
          "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1

$cmd = "cd '$wslRepo' && PYTHONDONTWRITEBYTECODE=1 ~/pkocr_nano-1.0/.venv/bin/python -u scripts/label_lines.py --split $Split --port $Port"
$server = Start-Process wsl.exe -ArgumentList @("-d", "Ubuntu-24.04", "-u", "pkocr", "--", "bash", "-c", "`"$cmd`"") -NoNewWindow -PassThru

# Wait until the tool answers (a raw TCP check: writes nothing anywhere).
$ready = $false
for ($i = 0; $i -lt 120 -and -not $server.HasExited; $i++) {
    try { $c = New-Object System.Net.Sockets.TcpClient; $c.Connect("127.0.0.1", $Port); $c.Close(); $ready = $true; break }
    catch { Start-Sleep -Milliseconds 500 }
}
if (-not $ready) { Write-Host "The labelling tool did not start; see the messages above."; exit 1 }

$url = "http://localhost:$Port"
if ($edge) {
    Start-Process $edge -ArgumentList @("--user-data-dir=`"$profileDir`"", "--disk-cache-dir=`"$profileDir\cache`"",
                                        "--no-first-run", "--no-default-browser-check", "--app=$url")
} else {
    Write-Host "Edge not found: open $url yourself."
}
Wait-Process -Id $server.Id
