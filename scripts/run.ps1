<#
.SYNOPSIS
Run helpers for sunset-forecast project on Windows (replaces Makefile targets).
Usage: .\scripts\run.ps1 <command>

Phase 1 Commands:
  test         - Run pytest
  notebook     - Start Jupyter notebook server
  sites        - Build/fetch site metadata table
  windows      - Test sunset window calculations
  download     - Download images (supports --dry-run, --limit, --site)
  quality      - Run image quality checks
  rate         - Launch interactive image rating tool
  weather      - Test HRRR/GFS archive access and benchmarks

# Phase 2 Commands:
  masks        - List/create sky masks for sites
  mask-create  - Interactive sky mask creation tool

# Phase 3 Commands:
  weather      - Test HRRR/GFS archive access and benchmarks
  weather-features - Extract ray features from forecast data

Phase 4 Commands:
  pixel-features - Extract pixel features from images
  clip-features  - Extract CLIP embeddings from images
  labels         - Build label table from features and ratings
  rate-enhanced  - Launch enhanced rating tool with feature display

Phase 5+ Commands (not yet implemented):
  features     - Build the daily feature table
  train        - Train the models
  eval         - Run evaluation and write plots
  predict      - Run live prediction job locally
#>

param(
    [Parameter(Mandatory=$true, Position=0)]
    [ValidateSet("test", "notebook", "sites", "windows", "download", "quality", "rate", "rate-enhanced", "weather", "weather-features", "masks", "mask-create", "pixel-features", "clip-features", "labels", "features", "train", "eval", "predict")]
    [string]$Command,

    # Optional parameters for specific commands
    [switch]$DryRun,
    [int]$Limit = 50,
    [string]$Site = "",
    [string]$Output = "",
    [string]$Manifest = "",
    [string]$PixelFeatures = "",
    [string]$ClipFeatures = ""
)

$ErrorActionPreference = "Stop"

# Resolve project root from script location (handles spaces in path)
$scriptRoot = Split-Path -Parent $PSScriptRoot
$projectRoot = $scriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$testsDir = Join-Path $projectRoot "tests"
$notebooksDir = Join-Path $projectRoot "notebooks"
$scriptsDir = Join-Path $projectRoot "scripts"
$dataDir = Join-Path $projectRoot "data"

if (-not (Test-Path $python)) {
    Write-Host "Virtual environment not found at $python" -ForegroundColor Red
    Write-Host "Run .\scripts\setup.ps1 first" -ForegroundColor Yellow
    exit 1
}

Write-Host "=== sunset-forecast: $Command ===" -ForegroundColor Cyan

function Run-Python {
    param([string[]]$PyArgs)
    & $python @PyArgs
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) { exit $exitCode }
}

function Run-Script {
    param([string]$ScriptName, [string[]]$Args)
    $scriptPath = Join-Path $scriptsDir $ScriptName
    if (-not (Test-Path $scriptPath)) {
        Write-Host "Script not found: $scriptPath" -ForegroundColor Red
        exit 1
    }
    Run-Python $scriptPath @Args
}

switch ($Command) {
    "test" {
        Write-Host "Running tests..." -ForegroundColor Yellow
        Run-Python "-m", "pytest", $testsDir, "-v"
    }

    "notebook" {
        Write-Host "Starting Jupyter notebook server..." -ForegroundColor Yellow
        Run-Python "-m", "jupyter", "notebook", "--notebook-dir", $notebooksDir
    }

    "sites" {
        Write-Host "Building site metadata table..." -ForegroundColor Yellow
        Run-Python "-c", "from src.sunset.sites import build_site_table; df = build_site_table(); print(f'Built table with {len(df)} sites'); print(df[['site_id','site_name','latitude','longitude','camera_azimuth','verification_status']].to_string())"
    }

    "windows" {
        Write-Host "Testing sunset window calculations..." -ForegroundColor Yellow
        Run-Python "-c", "from src.sunset.windows import calculate_sunset_window, calculate_sunset_windows_for_period; from datetime import datetime; w = calculate_sunset_window('test', 39.7392, -104.9903, datetime(2024,6,21)); print(f'Sunset: {w.sunset_time}'); print(f'Window: {w.window_start} to {w.window_end}'); print(f'Azimuth: {w.sunset_azimuth:.1f}°'); print('DST test:'); [calculate_sunset_window('test', 39.7392, -104.9903, datetime.fromisoformat(d)) for d in ['2024-03-09','2024-03-10','2024-03-11','2024-11-02','2024-11-03','2024-11-04']]"
    }

    "download" {
        Write-Host "Downloading sunset window images..." -ForegroundColor Yellow

        $args = @("--manifest", "data/interim/image_manifest.parquet")
        if ($DryRun) { $args += "--dry-run" }
        if ($Limit) { $args += "--limit", $Limit.ToString() }
        if ($Site) { $args += "--site", $Site }
        if ($Output) { $args += "--output", $Output }

        Write-Host "Note: PhenoCam access requires authentication. Using local test images." -ForegroundColor Gray
        Run-Script "download_images.py" $args
    }

    "quality" {
        Write-Host "Running image quality checks..." -ForegroundColor Yellow
        Run-Python "-c", "from src.sunset.image_quality import check_image_quality; from pathlib import Path; import sys; test_dir = Path('data/test_images'); [print(f'{f.name}: {check_image_quality(f).valid}') for f in test_dir.glob('*.jpg')] if test_dir.exists() else print('Test images not found')"
    }

    "rate" {
        Write-Host "Launching image rating tool..." -ForegroundColor Yellow
        $args = @("--manifest", "data/interim/image_manifest.parquet", "--output", "data/labels/initial_50_ratings.csv", "--max-images", $Limit.ToString())
        if ($Output) { $args = @("--manifest", "data/interim/image_manifest.parquet", "--output", $Output, "--max-images", $Limit.ToString()) }
        Run-Script "rate_images.py" $args
    }

    "rate-enhanced" {
        Write-Host "Launching enhanced image rating tool (Phase 4)..." -ForegroundColor Yellow
        $args = @("--manifest", "data/interim/image_manifest.parquet", "--output", "data/labels/initial_50_ratings.csv", "--max-images", $Limit.ToString(), "--enhanced")
        if ($Output) { $args = @("--manifest", "data/interim/image_manifest.parquet", "--output", $Output, "--max-images", $Limit.ToString(), "--enhanced") }
        if ($PixelFeatures) { $args += "--pixel-features", $PixelFeatures }
        if ($ClipFeatures) { $args += "--clip-features", $ClipFeatures }
        Run-Script "rate_images.py" $args
    }

    "weather" {
        Write-Host "Testing HRRR/GFS archive access and benchmarks..." -ForegroundColor Yellow
        Run-Python "-c", "
import time
from datetime import datetime
from pathlib import Path
from herbie import Herbie
import xarray as xr

SAVE_DIR = Path('data/grib_weather_test')
SAVE_DIR.mkdir(parents=True, exist_ok=True)
date = datetime(2024, 6, 15)

cloud_vars = ['TCDC:entire atmosphere', 'LCDC:low cloud layer', 'MCDC:middle cloud layer', 'HCDC:high cloud layer', 'RH:2 m', 'TMP:2 m', 'PRATE:surface']

print('=== HRRR (fxx=10) ===')
for var in cloud_vars:
    try:
        H = Herbie(date, model='hrrr', fxx=10, save_dir=SAVE_DIR, verbose=False)
        start = time.time()
        path = H.download(var, save_dir=SAVE_DIR, overwrite=False, verbose=False)
        elapsed = time.time() - start
        size = Path(path).stat().st_size
        ds = xr.open_dataset(path, engine='cfgrib')
        print(f'  {var}: {size/1024:.1f} KB, {elapsed:.1f}s, vars={list(ds.data_vars)}')
        ds.close()
    except Exception as e:
        print(f'  {var}: FAILED - {e}')

print()
print('=== GFS (fxx=36) ===')
for var in cloud_vars:
    try:
        G = Herbie(date, model='gfs', fxx=36, save_dir=SAVE_DIR, verbose=False)
        start = time.time()
        path = G.download(var, save_dir=SAVE_DIR, overwrite=False, verbose=False)
        elapsed = time.time() - start
        size = Path(path).stat().st_size
        ds = xr.open_dataset(path, engine='cfgrib', filter_by_keys={'stepType': 'instant'})
        print(f'  {var}: {size/1024:.1f} KB, {elapsed:.1f}s, vars={list(ds.data_vars)}')
        ds.close()
    except Exception as e:
        print(f'  {var}: FAILED - {e}')
"
    }

    "weather-features" {
        Write-Host "Extracting ray features from forecast data..." -ForegroundColor Yellow
        Write-Host "Using historical dates (June 2024) where archive data exists..." -ForegroundColor Gray
        Run-Python "-c", "
from src.sunset.sites import get_provisional_sites
from src.sunset.windows import calculate_sunset_windows_for_period
from src.sunset.weather import ForecastConfig, batch_extract_features
from datetime import datetime, timedelta

# Get sites
sites = get_provisional_sites()
site_dicts = [{'site_id': s.site_id, 'lat': s.latitude, 'lon': s.longitude} for s in sites]

# Use historical dates where archive data is available
start_date = datetime(2024, 6, 15)
end_date = datetime(2024, 6, 21)

all_windows = []
for site in sites:
    windows = calculate_sunset_windows_for_period(
        site.site_id, site.latitude, site.longitude,
        start_date, end_date, site.timezone
    )
    all_windows.extend(windows)

print(f'Processing {len(all_windows)} windows for {len(sites)} sites')

# HRRR 10h lead (limit to first 3 sites for speed)
hrrr_config = ForecastConfig(model='hrrr', lead_hours=10)
hrrr_features = batch_extract_features(site_dicts[:3], all_windows, hrrr_config, overwrite=False)
print(f'HRRR 10h: extracted {len(hrrr_features)} feature rows')

# GFS 36h lead
gfs_config = ForecastConfig(model='gfs', lead_hours=36)
gfs_features = batch_extract_features(site_dicts[:3], all_windows, gfs_config, overwrite=False)
print(f'GFS 36h: extracted {len(gfs_features)} feature rows')

if len(hrrr_features) > 0:
    print('\\nHRRR features columns:', list(hrrr_features.columns)[:10], '...')
if len(gfs_features) > 0:
    print('GFS features columns:', list(gfs_features.columns)[:10], '...')
"
    }

    "masks" {
        Write-Host "Listing sky masks..." -ForegroundColor Yellow
        Run-Python "-c", "from src.sunset.masks import list_masks; masks = list_masks(); print(f'Found {len(masks)} masks:'); [print(f'  {m.site_id}: {m.mask_path} ({m.image_width}x{m.image_height}) sky={m.sky_fraction():.3f} valid={m.valid_from} to {m.valid_to}') for m in masks]"
    }

    "mask-create" {
        Write-Host "Interactive sky mask creation..." -ForegroundColor Yellow
        if (-not $Site) {
            Write-Host "Error: --site parameter required for mask-create" -ForegroundColor Red
            exit 1
        }
        # Find a reference image for the site
        $refDir = Join-Path $dataDir "raw\images\$Site"
        if (-not (Test-Path $refDir)) {
            Write-Host "Error: No reference images found at $refDir" -ForegroundColor Red
            exit 1
        }
        $refImage = Get-ChildItem $refDir -Recurse -Filter "*.jpg" | Select-Object -First 1
        if (-not $refImage) {
            Write-Host "Error: No JPG images found for site $Site" -ForegroundColor Red
            exit 1
        }
        Write-Host "Using reference image: $($refImage.FullName)" -ForegroundColor Cyan
        Run-Python "-c", "from src.sunset.masks import create_mask_interactive; from pathlib import Path; create_mask_interactive(Path('$($refImage.FullName)'), '$Site')"
    }

    "pixel-features" {
        Write-Host "Extracting pixel features from images..." -ForegroundColor Yellow
        $args = @("--manifest", $Manifest)
        if ($Output) { $args += "--output", $Output }
        if ($Limit) { $args += "--limit", $Limit.ToString() }
        if ($Site) { $args += "--site", $Site }
        Run-Script "extract_pixel_features.py" $args
    }

    "clip-features" {
        Write-Host "Extracting CLIP features from images..." -ForegroundColor Yellow
        $args = @("--manifest", $Manifest)
        if ($Output) { $args += "--output", $Output }
        if ($Limit) { $args += "--limit", $Limit.ToString() }
        if ($Site) { $args += "--site", $Site }
        Run-Script "extract_clip_features.py" $args
    }

    "labels" {
        Write-Host "Building label table..." -ForegroundColor Yellow
        $args = @()
        if ($Manifest) { $args += "--manifest", $Manifest }
        if ($PixelFeatures) { $args += "--pixel-features", $PixelFeatures }
        if ($ClipFeatures) { $args += "--clip-features", $ClipFeatures }
        if ($Output) { $args += "--output", $Output }
        if ($Limit) { $args += "--max-images", $Limit.ToString() }
        Run-Python "-c", "from src.sunset.labels import build_label_table; from pathlib import Path; build_label_table(Path('data/interim/image_manifest.parquet'), Path('data/features/pixel_features.parquet') if Path('data/features/pixel_features.parquet').exists() else None, Path('data/features/clip_features.parquet') if Path('data/features/clip_features.parquet').exists() else None, Path('data/labels/human_ratings.csv') if Path('data/labels/human_ratings.csv').exists() else Path('data/labels/initial_50_ratings.csv'), Path('data/labels/final_label_table.parquet'))"
    }

    "features" {
        Write-Host "Building daily feature table..." -ForegroundColor Yellow
        Write-Host "NOT YET IMPLEMENTED - will be added in Phase 5" -ForegroundColor Gray
        exit 1
    }
    "train" {
        Write-Host "Training models..." -ForegroundColor Yellow
        Write-Host "NOT YET IMPLEMENTED - will be added in Phase 5" -ForegroundColor Gray
        exit 1
    }
    "eval" {
        Write-Host "Running evaluation..." -ForegroundColor Yellow
        Write-Host "NOT YET IMPLEMENTED - will be added in Phase 6" -ForegroundColor Gray
        exit 1
    }
    "predict" {
        Write-Host "Running live prediction..." -ForegroundColor Yellow
        Write-Host "NOT YET IMPLEMENTED - will be added in Phase 7" -ForegroundColor Gray
        exit 1
    }
}

Write-Host "`nDone." -ForegroundColor Green