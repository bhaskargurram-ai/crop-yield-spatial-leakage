#!/usr/bin/env bash
# Download the raw public inputs into ./data/raw (run from the repository root).
set -euo pipefail
mkdir -p data/raw/geo data/raw/jtr data/raw/power
# US county boundaries (GeoJSON, FIPS ids)
curl -L -o data/raw/geo/counties.json \
  https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json
# Corn Belt county table: NASS corn yield + Daymet V4 monthly weather + SSURGO 0-30 cm soil,
# processed by J. T. Roberts III (corn-yield-thesis, commit 5009e02). Not redistributed here.
curl -L -o data/raw/jtr/cb.csv \
  https://raw.githubusercontent.com/JTRIII/corn-yield-thesis/5009e02/data/processed/corn_belt_yield_weather_soil.csv
echo "Now run: python scripts/01_fetch_power.py   (NASA POWER MERRA-2 from AWS Open Data, anonymous S3, ~320 MB)"
