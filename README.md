# DCTS-TCN

**Degradation-clock temporal convolutional survival learning for remaining useful life prediction of water supply pipes**

DCTS-TCN is a continuous-time survival model for post-repair water-pipe remaining useful life (RUL). It converts a causal event-history representation into an asset-specific degradation velocity and a valid mixture-Weibull survival distribution. The package includes data acquisition, leakage-safe cohort construction, model training, evaluation, comparison models, uncertainty analysis, and figure generation.

## Highlights

- Origin-indexed recurrent-event cohort with administrative right censoring.
- Eight-year history represented by 32 quarterly bins and 12 dynamic channels.
- Four residual causal TCN blocks with dilations `1, 2, 4, 8`.
- Positive asset-specific degradation velocity that warps calendar time.
- Four-component continuous mixture-Weibull survival field.
- End-to-end right-censored negative log-likelihood.
- Survival curves, horizon-specific break risk, and 30-year restricted-mean RUL.
- Chronological train/validation/test split and train-only normalization.
- Kaplan–Meier, Cox-PH, Weibull-AFT, XGBoost-AFT, MLP-Surv, LSTM-Surv, and TCN-Surv comparisons.
- C-index, time-dependent AUC, IPCW Brier score, integrated Brier score, event-only error, calibration, subgroup analysis support, and nonparametric bootstrap intervals.

## Repository layout

```text
.
├── configs/default.yaml          # Study configuration
├── data/README.md                # Data schema and snapshot note
├── examples/                     # Synthetic-data smoke test
├── scripts/                      # Command-line workflow wrappers
├── src/dcts_tcn/
│   ├── data.py                   # Download and cohort construction
│   ├── model.py                  # DCTS-TCN and survival likelihood
│   ├── training.py               # Training, checkpoints, predictions
│   ├── metrics.py                # Censoring-aware evaluation
│   ├── baselines.py              # Statistical and neural comparisons
│   ├── figures.py                # Standard plots
│   └── synthetic.py              # Synthetic event-record generator
└── tests/                        # Unit and workflow tests
```

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e .
```

For development and testing:

```bash
pip install -e ".[dev]"
pytest
```

## Quick start with synthetic data

This path runs without downloading municipal records and is useful for checking the complete environment.

```bash
python examples/make_synthetic_data.py \
  --output data/raw/synthetic_breaks.csv \
  --assets 180

python scripts/prepare_data.py \
  --input-csv data/raw/synthetic_breaks.csv \
  --output-dir data/processed_synthetic

python scripts/train_model.py \
  --cohort-dir data/processed_synthetic \
  --output-dir outputs/synthetic \
  --skip-bootstrap

python scripts/make_figures.py \
  --cohort-dir data/processed_synthetic \
  --run-dir outputs/synthetic \
  --output-dir outputs/synthetic_figures
```

The installed console commands provide the same functions:

```bash
dcts-prepare --input-csv data/raw/synthetic_breaks.csv --output-dir data/processed_synthetic
dcts-train --cohort-dir data/processed_synthetic --output-dir outputs/synthetic --skip-bootstrap
dcts-figures --cohort-dir data/processed_synthetic --run-dir outputs/synthetic
```

## Public-data workflow

### 1. Download the public feature layer

```bash
python scripts/download_data.py \
  --output data/raw/water_main_breaks.csv
```

The downloader queries all object IDs, retrieves records in chunks, requests WGS84 geometry, and writes longitude and latitude into the CSV.

### 2. Construct the recurrent survival cohort

```bash
python scripts/prepare_data.py \
  --input-csv data/raw/water_main_breaks.csv \
  --config configs/default.yaml \
  --output-dir data/processed
```

The default study settings are:

| Setting | Value |
|---|---:|
| Database closure | 2022-10-28 |
| Training origins | through 2012 |
| Validation origins | 2013–2016 |
| Test origins | 2017–2022 |
| History window | 32 quarters |
| Dynamic channels | 12 |

Every recorded incident is a post-repair prediction origin. The next incident supplies an observed event duration; the final origin for an asset is censored at the configured closure date. All history features are generated using records available on or before the origin date.

### 3. Train and evaluate DCTS-TCN

```bash
python scripts/train_model.py \
  --cohort-dir data/processed \
  --config configs/default.yaml \
  --output-dir outputs/dcts_tcn
```

This command trains the model, restores the checkpoint with the lowest validation negative log-likelihood, evaluates the future test block, and runs 600 fixed-prediction bootstrap resamples by default. Use `--skip-bootstrap` for a faster development run.

To evaluate an existing checkpoint:

```bash
python scripts/evaluate_model.py \
  --cohort-dir data/processed \
  --checkpoint outputs/dcts_tcn/best_model.pt \
  --output-dir outputs/dcts_tcn
```

### 4. Run comparison models

```bash
python scripts/train_baselines.py \
  --cohort-dir data/processed \
  --config configs/default.yaml \
  --output-dir outputs/baselines
```

Use `--skip-xgboost` when XGBoost is not required.

### 5. Generate figures

```bash
python scripts/make_figures.py \
  --cohort-dir data/processed \
  --run-dir outputs/dcts_tcn \
  --output-dir outputs/figures
```

### One-command workflow

```bash
python scripts/run_all.py --skip-bootstrap
```

A local cleaned CSV can be supplied with `--input-csv`; otherwise the public feature layer is downloaded.

## Input data schema

The preparation code accepts case-insensitive aliases for the following required fields:

| Canonical field | Meaning |
|---|---|
| `ASSETID` | Stable pipe/asset identifier |
| `INCIDENT_DATE` | Incident date; ISO dates and ArcGIS epoch milliseconds are supported |
| `ASSET_YEAR_INSTALLED` | Installation year |
| `ASSET_SIZE` | Pipe diameter/size |
| `ASSET_MATERIAL` | Pipe material |

Optional event fields are used when present:

- `BREAK_TYPE`
- `HOUR_IMPACTED`
- `BREAK_NATURE`
- `BREAK_APPARENT_CAUSE`
- `LONGITUDE` and `LATITUDE`, or geometry returned by the downloader

The exact aliases are documented in `src/dcts_tcn/data.py`.

## Feature construction

For origin \(i\), the dynamic input \(X_i \in \mathbb{R}^{32\times12}\) contains:

1. incident count;
2. main-break count;
3. service-break count;
4. service-impact duration in days;
5. age-related apparent cause;
6. corrosion-related apparent cause;
7. external/weather-related cause;
8. corrosion failure nature;
9. circumferential/longitudinal failure nature;
10. joint/fitting failure nature;
11. normalized quarter-of-year coordinate;
12. normalized cumulative incident damage.

The static vector contains standardized `log1p` diameter, age at origin, latitude, longitude, normalized previous-incident count, and one-hot material indicators. Numeric statistics and the previous-incident normalization maximum are estimated from the training period only and saved to `scaler.json`.

## Model

The causal TCN returns a compact state \(h_i\), which is fused with static descriptors to obtain \(z_i\). The positive degradation velocity is

\[
  v_i = \operatorname{softplus}(w_v^\top z_i+b_v)+0.2.
\]

For four Weibull components, the model predicts mixture weights \(\pi_{im}\), asset-conditioned scales \(\alpha_{im}\), and globally shared shapes \(\kappa_m\). Its survival function is

\[
S_i(u)=\sum_{m=1}^{4}\pi_{im}
\exp\left[-\left(\frac{v_i u}{\alpha_{im}}\right)^{\kappa_m}\right].
\]

The training loss is the exact right-censored negative log-likelihood

\[
\mathcal{L}=-\frac{1}{N}\sum_i
\left[\delta_i\log f_i(T_i)+(1-\delta_i)\log S_i(T_i)\right].
\]

Restricted-mean RUL is evaluated by numerical integration of the survival curve over the configured planning horizon.

## Default optimization settings

| Hyperparameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 1.5e-3 |
| Weight decay | 2e-4 |
| Batch size | 128 |
| Gradient-norm clipping | 5 |
| Maximum epochs | 22 |
| Early-stopping patience | 4 |
| Seed | 2026 |

All settings can be changed in `configs/default.yaml`. The checkpoint stores both the project configuration and the resolved model dimensions.

## Outputs

A standard DCTS-TCN run writes:

```text
outputs/dcts_tcn/
├── best_model.pt
├── training_history.csv
├── training_summary.json
├── metrics.json
├── calibration.csv
└── test_predictions.csv
```

`test_predictions.csv` includes, for every future test origin:

- predicted restricted-mean RUL;
- degradation velocity;
- survival and risk at each configured horizon;
- mixture weights;
- Weibull scales and shapes.

## Evaluation notes

- Harrell's C-index uses negative predicted RUL as the risk score.
- Time-dependent AUC uses cumulative/dynamic case-control definitions.
- Brier scores use inverse probability of censoring weights estimated from the training period.
- Integrated Brier score is the trapezoidal average over configured horizons.
- Event-only MAE and RMSE are reported as complementary diagnostics, not as complete censored-survival criteria.
- Calibration bins compare mean predicted risk with within-bin Kaplan–Meier observed risk.
- Bootstrap intervals resample the fixed chronological test origins and do not retrain the model.

## Data versioning

The public municipal feature layer is updated over time. The default configuration filters records after the study closure date, but a current download may still differ from an archived cleaned snapshot because earlier records or field coding can be revised. For an exact archived analysis, keep the source CSV together with a checksum and use it as the `--input-csv` argument. Generated cohort metadata records the configured closure date and split boundaries.

Municipal records are not redistributed in this package. Review the data provider's terms and the engineering context before operational use.

## Tests

```bash
pytest
```

The test suite checks cohort construction, temporal causality support, survival validity and monotonicity, censoring-aware metrics, and a short end-to-end training/evaluation run.

## Citation

Citation metadata are provided in `CITATION.cff`. Please cite the associated manuscript and this software release when using the package.

## License

The software is released under the MIT License. Source data remain subject to their provider's terms.
