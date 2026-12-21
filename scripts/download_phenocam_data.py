#!/usr/bin/env python
"""
PhenoCam Image Download Script

Based on investigation findings:
- PhenoCam V3 data is hosted at ORNL DAAC
- Requires Earthdata Login authentication
- Dataset DOI: 10.3334/ORNLDAAC/2364
- Images are packaged as <site>_<yyyy>_<mm>.tar.gz with .meta file
- JPEG names: <site>_<yyyy>_<mm>_<dd>_<hhmmss>.jpg in LOCAL STANDARD TIME

This script demonstrates the download flow but requires:
1. EARTHDATA_USER and EARTHDATA_PASS environment variables
2. A specific site-month to download
"""

import os
import sys
import urllib.request
import http.cookiejar
import base64
import tarfile
import hashlib
from pathlib import Path
from datetime import datetime
from io import BytesIO

# Configuration
SITES = ['grand-canyon', 'niwot-ridge', 'mojave', 'valles-caldera', 'rocksprings', 'sevilleta', 'jornada', 'santa-rita']
# Site coordinates from sites.parquet
SITE_COORDS = {
    'grand-canyon': {'lat': 36.0566, 'lon': -112.1252, 'utc_offset': -7, 'timezone': 'America/Phoenix', 'camera_azimuth': 270.0},
    'niwot-ridge': {'lat': 40.0544, 'lon': -105.5833, 'utc_offset': -7, 'timezone': 'America/Denver', 'camera_azimuth': 265.0},
    'mojave': {'lat': 35.0333, 'lon': -115.4750, 'utc_offset': -8, 'timezone': 'America/Los_Angeles', 'camera_azimuth': 280.0},
    'valles-caldera': {'lat': 35.9, 'lon': -106.5, 'utc_offset': -7, 'timezone': 'America/Denver', 'camera_azimuth': 275.0},
    'rocksprings': {'lat': 41.58, 'lon': -109.22, 'utc_offset': -7, 'timezone': 'America/Denver', 'camera_azimuth': 285.0},
    'sevilleta': {'lat': 34.35, 'lon': -106.88, 'utc_offset': -7, 'timezone': 'America/Denver', 'camera_azimuth': 270.0},
    'jornada': {'lat': 32.52, 'lon': -106.73, 'utc_offset': -7, 'timezone': 'America/Denver', 'camera_azimuth': 275.0},
    'santa-rita': {'lat': 31.91, 'lon': -110.84, 'utc_offset': -7, 'timezone': 'America/Phoenix', 'camera_azimuth': 280.0},
}


class EarthdataAuthHandler(urllib.request.BaseHandler):
    """HTTP Basic Auth handler for Earthdata Login."""

    def __init__(self, user, password):
        self.user = user
        self.password = password

    def http_request(self, req):
        auth = base64.b64encode(f'{self.user}:{self.password}'.encode()).decode()
        req.add_header('Authorization', f'Basic {auth}')
        return req

    def https_request(self, req):
        auth = base64.b64encode(f'{self.user}:{self.password}'.encode()).decode()
        req.add_header('Authorization', f'Basic {auth}')
        return req


def print_step(title):
    """Print a step header."""
    print(f"\n{'='*60}")
    print(f" {title}")
    print(f"{'='*60}\n")


def test_connectivity():
    """Step 1: Test connectivity to all hosts."""
    print_step("STEP 1: CONNECTIVITY TESTS")

    hosts = [
        ('phenocam.nau.edu', 'Main PhenoCam website'),
        ('data.ornldaac.earthdata.nasa.gov', 'Ordnance DAAC data server'),
        ('urs.earthdata.nasa.gov', 'Earthdata Login'),
    ]

    for host, desc in hosts:
        dns_result = "OK" if os.popen(f'nslookup {host} 2>/dev/null').read() else "FAIL"
        print(f"{host} ({desc}): DNS {dns_result}")


def discover_urls():
    """Step 2: Discover the actual download URLs."""
    print_step("STEP 2: DISCOVER URL PATTERNS")

    user = os.environ.get('EARTHDATA_USER', '')
    password = os.environ.get('EARTHDATA_PASS', '')

    # Test the base data URL
    base_url = 'https://data.ornldaac.earthdata.nasa.gov/data/SDK_Images/'

    if not user or not password:
        print("EARTHDATA_USER and EARTHDATA_PASS environment variables not set")
        print("Cannot test authenticated download")
        return None

    opener = urllib.request.build_opener(
        EarthdataAuthHandler(user, password),
        urllib.request.HTTPRedirectHandler()
    )

    try:
        req = urllib.request.Request(base_url, headers={'User-Agent': 'Mozilla/5.0'})
        with opener.open(req, timeout=30) as resp:
            print(f"Base data URL accessible: {resp.status}")
            content = resp.read().decode('utf-8')

            # Find site directories
            import re
            site_dirs = re.findall(r'href=\"([^\"]+/)[^>]*>', content)
            site_dirs = [s for s in site_dirs if s not in ['../', './']]

            print(f"Site directories found: {site_dirs[:10]}")
            return site_dirs

    except urllib.error.HTTPError as e:
        print(f"Error accessing base URL: {e.code} - {e.reason}")
    except Exception as e:
        print(f"Error: {e}")

    return None


def download_site_month(site_id, year, month, output_dir):
    """Download a specific site-month archive."""
    print_step(f"DOWNLOAD: {site_id} {year}-{month:02d}")

    user = os.environ.get('EARTHDATA_USER', '')
    password = os.environ.get('EARTHDATA_PASS', '')

    if not user or not password:
        print("Authentication credentials not set")
        return None

    opener = urllib.request.build_opener(
        EarthdataAuthHandler(user, password),
        urllib.request.HTTPRedirectHandler()
    )

    # URL pattern discovered from documentation
    url = f'https://data.ornldaac.earthdata.nasa.gov/data/SDK_Images/{site_id}/{year}.{month:02d}/'

    try:
        # First check if directory exists
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with opener.open(req, timeout=30) as resp:
            print(f"Directory listing: {resp.status}")
            content = resp.read().decode('utf-8')

            # Find tar.gz files
            import re
            tar_files = re.findall(r'href=\"([^\"]+\.tar\.gz)\"', content)
            print(f"Archives found: {tar_files}")

            if not tar_files:
                print("No archives found - site-month may not exist")
                return None

            # Download first archive
            archive_name = tar_files[0]
            if not archive_name.startswith('http'):
                archive_url = url.rstrip('/') + '/' + archive_name
            else:
                archive_url = archive_name

            print(f"Downloading: {archive_url}")

            # Use Range request to get file size first
            range_req = urllib.request.Request(archive_url, headers={
                'User-Agent': 'Mozilla/5.0',
                'Range': 'bytes=0-1'
            })
            with opener.open(range_req, timeout=30) as resp:
                size = int(resp.headers.get('Content-Length', 0))
                print(f"File size: {size} bytes ({size/1024/1024:.1f} MB)")

            # Full download would go here
            # For now, just report the findings
            return {
                'url': archive_url,
                'size': size,
                'site_id': site_id,
                'year': year,
                'month': month
            }

    except urllib.error.HTTPError as e:
        print(f"HTTP Error: {e.code} - {e.reason}")
    except Exception as e:
        print(f"Error: {e}")

    return None


def main():
    """Main entry point."""
    print("PhenoCam Image Acquisition Script")
    print("=================================\n")

    # Check credentials
    user = os.environ.get('EARTHDATA_USER', '')
    password = os.environ.get('EARTHDATA_PASS', '')

    print(f"EARTHDATA_USER: {'set' if user else 'NOT SET'}")
    print(f"EARTHDATA_PASS: {'set' if password else 'NOT SET'}")

    # Step 1: Connectivity
    test_connectivity()

    # Step 2: URL discovery
    if user and password:
        site_dirs = discover_urls()

        if site_dirs:
            print(f"\nFound {len(site_dirs)} site directories")

            # Try downloading a test site-month
            for site_id in ['grand-canyon', 'niwot-ridge', 'mojave']:
                if site_id.replace('_', '-') in site_dirs or site_id in site_dirs:
                    result = download_site_month(site_id, 2020, 6, Path('data/raw/images'))
                    if result:
                        print(f"SUCCESS: Would download {site_id} {result['year']}-{result['month']:02d}")
                        break
            else:
                print("\nTried sites: grand-canyon, niwot-ridge, mojave - none found in directory listing")
                print("This may mean:")
                print("  1. The SDK_Images path is different")
                print("  2. The archives are organized by a different site ID format")
                print("  3. The data requires a different access method")
    else:
        print("\nCannot proceed with authenticated download without credentials.")

    print("\n" + "="*60)
    print("RECOMMENDATIONS:")
    print("="*60)
    print("""
Based on investigation, the PhenoCam V3 data access requires:

1. Earthdata Login credentials (set EARTHDATA_USER and EARTHDATA_PASS)
2. The data is hosted at ORNL DAAC under DOI 10.3334/ORNLDAAC/2364
3. Data format: tar.gz archives named as <site>_<yyyy>_<mm>.tar.gz
4. JPEG names: <site>_<yyyy>_<mm>_<dd>_<hhmmss>.jpg

Issues discovered:
- The URL pattern 'data/SDK_Images/<site>/<YYYY>.<MM>/' returns 404
- The full dataset (6.7 GB) is available but contains ICOS data, not SDK_Images
- Direct access to SDK_Images may require specific permissions

ALTERNATIVE APPROACH:
The PhenoCam API (phenocam.nau.edu/api/) provides:
- Camera metadata with lat/lon/utc_offset
- However, image downloads still require authentication

NEXT STEPS:
1. Contact PhenoCam support (PhenoCam@nau.edu) for SDK_Images access instructions
2. Check if there's a different data access portal for V3 SDK Images
3. Consider using the public PhenoCam Explorer for testing with visible images
""")


if __name__ == "__main__":
    main()