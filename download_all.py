"""
Master download script for all Helios-X v2 data sources.

Usage:
    python download_all.py [--config CONFIG_PATH]

Downloads data from:
  1. NASA POWER (hourly irradiance, no key needed)
  2. NREL NSRDB (validation, needs NREL API key)
  3. OpenAQ (PM2.5, needs OpenAQ API key)
  4. PVGIS (TMY validation, no key needed)
  5. Open-Meteo (weather, no key needed)
  6. OSM Overpass (buildings, no key needed)
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from data_pipeline import (
    download_nasa_power,
    download_nsrdb,
    download_openaq,
    download_pvgis,
    download_open_meteo,
    download_osm_buildings,
)


def main():
    parser = argparse.ArgumentParser(description="Download all Helios-X v2 data")
    parser.add_argument("--config", default=None, help="Config YAML path")
    parser.add_argument("--skip", nargs="*", default=[], help="Sources to skip")
    args = parser.parse_args()

    config = get_config(args.config)

    sources = [
        ("nasa_power", download_nasa_power, "NASA POWER (hourly irradiance)"),
        ("open_meteo", download_open_meteo, "Open-Meteo (weather)"),
        ("pvgis", download_pvgis, "PVGIS (TMY validation)"),
        ("osm_buildings", download_osm_buildings, "OSM Buildings (obstacles)"),
        ("openaq", download_openaq, "OpenAQ (PM2.5)"),
        ("nsrdb", download_nsrdb, "NREL NSRDB (validation)"),
    ]

    results = {}
    total_start = time.time()

    for source_key, module, description in sources:
        if source_key in args.skip:
            print(f"\n{'='*60}")
            print(f"SKIPPING: {description}")
            print(f"{'='*60}")
            continue

        print(f"\n{'='*60}")
        print(f"DOWNLOADING: {description}")
        print(f"{'='*60}")

        start = time.time()
        try:
            paths = module.download_all(config)
            elapsed = time.time() - start
            results[source_key] = {
                "status": "success",
                "files": len(paths),
                "time_seconds": round(elapsed, 1),
            }
            print(f"  Completed in {elapsed:.1f}s ({len(paths)} files)")

        except Exception as e:
            elapsed = time.time() - start
            results[source_key] = {
                "status": "failed",
                "error": str(e),
                "time_seconds": round(elapsed, 1),
            }
            print(f"  FAILED after {elapsed:.1f}s: {e}")

    # Summary
    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"DOWNLOAD SUMMARY (total: {total_elapsed:.1f}s)")
    print(f"{'='*60}")

    for source_key, result in results.items():
        status = result["status"]
        if status == "success":
            print(f"  {source_key:20s} OK  ({result['files']} files, {result['time_seconds']}s)")
        else:
            print(f"  {source_key:20s} FAIL ({result['error']})")

    # Check for failures
    failures = [k for k, v in results.items() if v["status"] == "failed"]
    if failures:
        print(f"\n  {len(failures)} source(s) failed: {', '.join(failures)}")
        print("  You can re-run with: python download_all.py --skip <sources_that_succeeded>")
        sys.exit(1)


if __name__ == "__main__":
    main()
