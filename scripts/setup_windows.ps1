# One-time setup for Windows 10/11. Run from the project root in PowerShell:
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#
# Installs Git, Python 3.13, Docker Desktop, Minikube and kubectl with winget
# if they are missing, then creates .venv with the project dependencies.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Install-IfMissing($command, $wingetId) {
    if (Get-Command $command -ErrorAction SilentlyContinue) {
        Write-Host "==> $command already installed"
    } else {
        Write-Host "==> Installing $wingetId"
        winget install -e --id $wingetId --accept-source-agreements --accept-package-agreements
    }
}

Install-IfMissing git      Git.Git
Install-IfMissing docker   Docker.DockerDesktop
Install-IfMissing minikube Kubernetes.minikube
Install-IfMissing kubectl  Kubernetes.kubectl

# "py" is the Python launcher; fall back to python on PATH.
$python = $null
foreach ($candidate in @(@("py", "-3.13"), @("py", "-3.12"), @("python"))) {
    try {
        $exe = $candidate[0]
        $rest = @($candidate | Select-Object -Skip 1)
        & $exe @rest -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { $python = $candidate; break }
    } catch { }
}
if (-not $python) {
    Write-Host "==> Installing Python 3.13"
    winget install -e --id Python.Python.3.13 --accept-source-agreements --accept-package-agreements
    Write-Host "Python was just installed. Close this terminal, open a new one and run this script again."
    exit 0
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "==> Creating .venv"
    $exe = $python[0]
    $rest = @($python | Select-Object -Skip 1)
    & $exe @rest -m venv .venv
}

Write-Host "==> Installing Python dependencies"
& .venv\Scripts\python.exe -m pip install --upgrade pip
& .venv\Scripts\python.exe -m pip install -r requirements-dev.txt

Write-Host ""
Write-Host "Done. If Docker Desktop or Minikube were just installed, open a new terminal"
Write-Host "and start Docker Desktop before continuing."
Write-Host "Activate the environment:   .venv\Scripts\Activate.ps1"
Write-Host "Then run the pipeline:      python manage.py all"
