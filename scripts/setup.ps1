<#
.SYNOPSIS
Setup script for sunset-forecast project on Windows.
Checks for uv, installs dependencies, and verifies GRIB support via cfgrib/eccodes.
#>

param(
    [switch]$ForceVenv,
    [switch]$SkipGribTest
)

$ErrorActionPreference = "Stop"

Write-Host "=== sunset-forecast Windows Setup ===" -ForegroundColor Cyan

# Resolve project root from script location (handles spaces in path)
$scriptRoot = Split-Path -Parent $PSScriptRoot
$projectRoot = $scriptRoot
$venvPath = Join-Path $projectRoot ".venv"
$requirementsPath = Join-Path $projectRoot "requirements.txt"
$gribTestPath = Join-Path $projectRoot "scripts\grib_test.py"

# Check Python version
$pythonVersion = python --version 2>&1
Write-Host "Python: $pythonVersion"
if ($pythonVersion -notmatch '3\.(1[1-9]|[2-9]\d)') {
    Write-Host "FAILED: Python 3.11 or newer required" -ForegroundColor Red
    exit 1
}

# Check for uv
$hasUv = $false
try {
    $uvVersion = & uv --version 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Found uv: $uvVersion" -ForegroundColor Green
        $hasUv = $true
    }
} catch {
    Write-Host "uv not found in PATH" -ForegroundColor Yellow
}

# Determine Python environment strategy
$useVenv = $ForceVenv -or -not $hasUv

if ($useVenv) {
    Write-Host "Using venv at $venvPath" -ForegroundColor Cyan
    if (-not (Test-Path $venvPath)) {
        Write-Host "Creating virtual environment..." -ForegroundColor Yellow
        python -m venv $venvPath
        $exitCode = $LASTEXITCODE
        if ($exitCode -ne 0) {
            Write-Host "FAILED: python -m venv exited $exitCode" -ForegroundColor Red
            exit $exitCode
        }
    } else {
        Write-Host "Virtual environment already exists at $venvPath (use -ForceVenv to recreate)" -ForegroundColor Gray
    }
    $python = Join-Path $venvPath "Scripts\python.exe"
} else {
    Write-Host "Using uv for package management" -ForegroundColor Cyan
    # Create uv venv
    if (-not (Test-Path $venvPath)) {
        Write-Host "Creating uv virtual environment..." -ForegroundColor Yellow
        & uv venv $venvPath
        $exitCode = $LASTEXITCODE
        if ($exitCode -ne 0) {
            Write-Host "FAILED: uv venv exited $exitCode" -ForegroundColor Red
            exit $exitCode
        }
    } else {
        Write-Host "Virtual environment already exists at $venvPath (use -ForceVenv to recreate)" -ForegroundColor Gray
    }
    $python = Join-Path $venvPath "Scripts\python.exe"
    # Ensure pip exists in uv venv
    Write-Host "Ensuring pip is available..." -ForegroundColor Yellow
    & $python -m ensurepip --upgrade
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Write-Host "FAILED: ensurepip exited $exitCode" -ForegroundColor Red
        exit $exitCode
    }
}

# Verify python executable exists
if (-not (Test-Path $python)) {
    Write-Host "FAILED: Python not found at $python" -ForegroundColor Red
    exit 1
}

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Yellow
& $python -m pip install --upgrade pip
$exitCode = $LASTEXITCODE
if ($exitCode -ne 0) {
    Write-Host "FAILED: pip upgrade exited $exitCode" -ForegroundColor Red
    exit $exitCode
}

# Install core packages first (GRIB stack)
Write-Host "Installing core packages (pvlib, herbie-data, xarray, cfgrib, eccodes)..." -ForegroundColor Yellow
$corePackages = @(
    "pvlib>=0.10.1",
    "herbie-data>=0.6.0",
    "xarray>=2023.10.0",
    "cfgrib>=0.9.12",
    "eccodes>=1.3.0"
)

foreach ($pkg in $corePackages) {
    Write-Host "Installing $pkg..." -ForegroundColor Gray
    & $python -m pip install $pkg
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Write-Host "FAILED: $pkg install exited $exitCode" -ForegroundColor Red
        exit $exitCode
    }
}

# Critical test: verify GRIB support works on native Windows
if (-not $SkipGribTest) {
    Write-Host "`n=== Critical Test: GRIB Support ===" -ForegroundColor Cyan

    if (-not (Test-Path $gribTestPath)) {
        Write-Host "FAILED: grib_test.py not found at $gribTestPath" -ForegroundColor Red
        exit 1
    }

    Write-Host "Testing GRIB read capability..." -ForegroundColor Yellow
    & $python $gribTestPath
    $exitCode = $LASTEXITCODE

    if ($exitCode -ne 0) {
        Write-Host "`nGRIB TEST FAILED on native Windows" -ForegroundColor Red
        Write-Host "cfgrib/eccodes could not open a GRIB file." -ForegroundColor Red
        Write-Host "Options:" -ForegroundColor Yellow
        Write-Host "  1. Use WSL2 (recommended for GRIB work on Windows)" -ForegroundColor Yellow
        Write-Host "  2. Use conda with conda-forge eccodes" -ForegroundColor Yellow
        Write-Host "  3. Try: conda install -c conda-forge eccodes cfgrib" -ForegroundColor Yellow
        exit 1
    } else {
        Write-Host "`nGRIB TEST PASSED - native Windows works!" -ForegroundColor Green
    }
}

# Install remaining packages
Write-Host "`nInstalling remaining packages..." -ForegroundColor Yellow
$remainingPackages = @(
    "pandas>=2.1.0",
    "numpy>=1.25.0",
    "pyarrow>=14.0.0",
    "matplotlib>=3.8.0",
    "opencv-python>=4.8.0",
    "Pillow>=10.0.0",
    "pyproj>=3.6.0",
    "geographiclib>=2.0",
    "jupyter>=1.0.0",
    "ipykernel>=6.27.0",
    "lightgbm>=4.3.0",
    "scikit-learn>=1.3.0",
    "shap>=0.43.0"
)

foreach ($pkg in $remainingPackages) {
    Write-Host "Installing $pkg..." -ForegroundColor Gray
    & $python -m pip install $pkg
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Write-Host "FAILED: $pkg install exited $exitCode" -ForegroundColor Red
        exit $exitCode
    }
}

# Register kernel if using venv
if ($useVenv) {
    Write-Host "`nRegistering Jupyter kernel..." -ForegroundColor Yellow
    & $python -m ipykernel install --user --name=sunset-forecast --display-name="Python (sunset-forecast)"
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Write-Host "FAILED: ipykernel install exited $exitCode" -ForegroundColor Red
        exit $exitCode
    }
}

Write-Host "`n=== Setup Complete ===" -ForegroundColor Green
Write-Host "Environment ready at: $venvPath" -ForegroundColor Cyan
Write-Host "Activate with: .\.venv\Scripts\Activate.ps1" -ForegroundColor Gray