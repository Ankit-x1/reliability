# Data

**Dataset:** AI4I 2020 Predictive Maintenance Dataset
**Source:** UCI Machine Learning Repository, https://archive.ics.uci.edu/dataset/601
**License:** CC BY 4.0
**Citation:** Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. Third International Conference on Artificial Intelligence for Industries (AI4I 2020).

> The data is **synthetic**. It was generated to look like real milling-machine data,
> but it is not actual factory data. Any conclusions are about the data-generating
> process, not a real plant.

## Included source file

The repository includes the original `data/raw/ai4i2020.csv` file so the analysis and tests can run immediately after cloning. The download script is retained as a recovery path if the CSV is removed.

```bash
python scripts/download_data.py
```

## Variables

| Column | Type | Description |
|---|---|---|
| UDI | int | Row identifier |
| Product ID | str | Product serial with quality-variant prefix |
| Type | cat | Product quality: L (low), M (medium), H (high). See the shares below |
| Air temperature [K] | float | Random walk, σ ≈ 2 K around 300 K |
| Process temperature [K] | float | Air temperature + 10 K, plus noise σ ≈ 1 K |
| Rotational speed [rpm] | int | Computed from 2860 W power, plus normal noise |
| Torque [Nm] | float | Normal around 40 Nm, σ = 10, no negatives |
| Tool wear [min] | int | Adds 5/3/2 min of wear for H/M/L on each process |
| Machine failure | 0/1 | 1 if at least one failure mode occurred |
| TWF | 0/1 | Tool-wear failure associated with a randomly selected replacement/failure point in the 200–240 min wear interval; this is not a deterministic threshold for every row |
| HDF | 0/1 | Heat dissipation failure (ΔT < 8.6 K **and** rpm < 1380) |
| PWF | 0/1 | Power failure (power < 3500 W or > 9000 W) |
| OSF | 0/1 | Overstrain failure (wear × torque > 11,000 / 12,000 / 13,000 min·Nm for L/M/H) |
| RNF | 0/1 | Random failure (p = 0.1% per process) |

## Differences between the UCI description and the CSV

The UCI page describes the dataset, but the CSV file differs from that description in several places.
**The analysis uses the CSV as supplied.** All probabilities, including the Bayes calculations,
use the observed shares, not the published ones.

| Quantity | UCI description | Observed in CSV |
|---|---|---|
| Share of L / M / H products | 50% / 30% / 20% | 60.00% / 29.97% / 10.03% (6,000 / 2,997 / 1,003) |
| Tool wear failures (TWF) | 51 | 46 |
| Heat dissipation failures (HDF) | 115 | 115 |
| Power failures (PWF) | 95 | 95 |
| Overstrain failures (OSF) | 98 | 98 |
| Random failures (RNF) | 5 | 19 |

## Label inconsistencies

UCI says `Machine failure` = 1 if any failure mode is 1. The CSV breaks that rule in 27 rows:

* **9 rows** have `Machine failure = 1` but no failure-mode flag.
* **18 rows** have `RNF = 1` but `Machine failure = 0`.

These rows are **kept unchanged**. The response variable is always the original `Machine failure` column.
The counts are recomputed on every run in `src/reliability/data.py::audit()` and saved to `results/summary.json`.

## Ordering

UCI lists the data as time-series, but the CSV has **no timestamps or sampling interval**.
Analyses that use row order describe *consecutive UDI-ordered operations*, not shifts or elapsed time.

## Derived features (created in `src/reliability/data.py`)

| Feature | Formula | Why |
|---|---|---|
| `temp_diff_k` | process temp − air temp | Drives heat dissipation failure |
| `power_w` | torque × rpm × 2π / 60 | Drives power failure |
| `strain_min_nm` | tool wear × torque | Drives overstrain failure |
