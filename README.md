# crop-yield-spatial-leakage

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25144755.svg)](https://doi.org/10.5281/zenodo.25144755)

Code, results and literature-audit sheets for:

> Bhaskar Gurram. *Random splits reward geography, not agronomy: a controlled re-benchmark of spatial and temporal leakage in tabular crop-yield machine learning, with a field-validation checklist.* Manuscript submitted.

The study keeps the data, predictors, preprocessing, hyper-parameters and seeds fixed. Only the rule that splits county-years into training and test sets changes, across twelve designs. It then measures how much each design inflates reported skill. Everything runs on a CPU: about four hours on 4 cores for the full benchmark.

## What is in this repository

| Folder | Contents |
|---|---|
| `scripts/` | The full pipeline, numbered in run order (see below). `bench_lib.py` holds the split generators, models and metrics. |
| `tables/` | Analysis-ready US-wide tables (`US_corn`, `US_soybeans`, `US_winter_wheat`), built from USDA NASS yields and NASA POWER weather; `nass_long.csv` (county yields 2000–2025); the Corn Belt feature list. |
| `results/` | Every CSV behind the paper's numbers, tables and figures: E1–E7, the data cross-checks and the literature-audit summaries. |
| `lit/` | Literature-audit coding sheets: the 287-record corpus (metadata only), the 100-record random sample, its manual coding, and the 26 full-text classifications. |
| `figures/`, `latex_tables/` | Figures and LaTeX tables as they appear in the manuscript. |

The Corn Belt table (`tables/CB.parquet`) is **not** included, because its source repository carries no licence. `fetch_inputs.sh` downloads that source, and `scripts/02_build_tables.py` rebuilds the table. Per-record prediction files (about 160 MB of parquet) are left out for size. `scripts/03_run_benchmark.py` regenerates them.

## Reproducing

```bash
pip install -r requirements.txt
./fetch_inputs.sh                         # county boundaries + Corn Belt source table
python scripts/01_fetch_power.py          # NASA POWER MERRA-2 daily weather (anonymous S3)
python scripts/02_build_tables.py         # analysis-ready tables
for d in CB_corn CB_soybeans US_corn US_soybeans US_winter_wheat; do
  python scripts/03_run_benchmark.py $d   # E1: 6 models x 12 split designs
done
python scripts/13_extra_seeds.py <dataset> <rf|mlp>   # extra seeds for RF and MLP
python scripts/05_feature_leakage.py CB_corn; python scripts/05_feature_leakage.py US_corn   # E3: feature leakage
python scripts/07_aoa_transfer.py         # E4: area of applicability and transfer
python scripts/11_size_matched.py         # E5: training-set size control
python scripts/12_nested_tuning.py        # E6: nested hyper-parameter tuning
python scripts/14_lead_time.py CB_corn,CB_soybeans,US_corn,US_soybeans   # E7: forecast lead time
python scripts/06_summarize.py && python scripts/09_tables.py
python scripts/08_figures.py && python scripts/10_graphical_abstract.py && python scripts/15_fig_lead_time.py
```

Run every command from the repository root. `scripts/04_lit_audit.py` documents how the literature corpus was coded. Its raw Semantic Scholar download is not redistributed, but the paper IDs and DOIs in `lit/audit_coded.csv` identify every record.

## Data sources

| Source | Used for | Licence |
|---|---|---|
| USDA NASS Quick Stats county yields | All yields | US government work, public domain |
| NASA POWER MERRA-2 daily data, AWS Registry of Open Data | US-wide weather | Open, no restrictions |
| Daymet V4 and SSURGO county aggregates from [JTRIII/corn-yield-thesis](https://github.com/JTRIII/corn-yield-thesis) at commit `5009e02` | Corn Belt weather and soil | Not redistributed here |
| [plotly/datasets](https://github.com/plotly/datasets) county GeoJSON | County centroids | MIT |

The yield data were verified in two ways:
- 24,626 of 24,644 Corn Belt corn records match the independent NASS mirror exactly.
- 331 values spot-checked against the official Quick Stats service all match.

Both checks are in `results/data_crosscheck*.csv`.

## Licence

The code is released under MIT; see `LICENSE`. The derived tables and results inherit the terms of their sources listed above.
