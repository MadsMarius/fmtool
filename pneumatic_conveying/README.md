# Pneumatic Conveying Analysis & Condition-Based Maintenance

A configurable, tested analysis pipeline and teaching notebook for dense-phase pneumatic conveying of
alumina to aluminium reduction pots. It turns raw SCADA conveying exports into validated cycles and a
frozen healthy baseline. On top of those it provides pot-level deterioration analysis, statistical process
control, degradation rates, a transparent health index, anomaly detection, a leakage-safe forecasting
comparison and a historical backtest.

**New here? Start with [`HOW_TO_USE.md`](HOW_TO_USE.md)**: setup, adding data, reading the results,
routine monitoring, recording maintenance and troubleshooting.

The notebook `pneumatic_conveying_analysis.ipynb` (sections 00–25) explains for every step *what* is
done, *why*, *how*, *how to interpret it*, its *limitations* and which *engineering decisions* it
supports.

## Quick start (Windows, VS Code)

```powershell
cd path\to\pneumatic_conveying
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# copy the SCADA exports (DPS_*_EXPORT_*.csv) into data\raw\
python -m pytest            # validation suite
```

Open `pneumatic_conveying_analysis.ipynb` in VS Code, select the `.venv` kernel and choose **Run All**.
The notebook runs top to bottom in about 30 s for ~30 000 records. Linux and macOS work the same way
(`source .venv/bin/activate`).

## Project layout

| Path | Content |
|---|---|
| `pneumatic_conveying_analysis.ipynb` | the analysis and teaching notebook |
| `conveying/` | tested Python package with all logic (one module per stage) |
| `config/schema_mapping.toml` | raw column → standard name mapping, file discovery, timestamp encodings |
| `config/lines.toml` | conveying line configuration (pots, order, sources, schedule, layout) |
| `config/maintenance_events.toml` | maintenance history and *unverified* external reference values |
| `config/analysis.toml` | statistical parameters (baseline windows, SPC constants, weights, …) |
| `tests/` | pytest suite on small synthetic fixtures |
| `data/raw/` | input exports (git-ignored) |
| `outputs/` | datasets, reports, figures, `_ERROR.txt` (git-ignored) |

| Module | Stage |
|---|---|
| `ingestion` | file discovery, delimiter sniffing, trailing-delimiter repair, ragged-row rejection, duplicate files, coverage |
| `schema` | column profiling, content-checked mapping suggestions, explicit mapping |
| `timestamps` | epoch / unit diagnostics, timestamp decoding, midnight crossing, DST offset, phase evidence |
| `quality` | reject / flag checks, duplicates, retained abnormal events, summary |
| `lines` | candidate-line discovery, source filtering, fleet (cross-line) index, unverified line proposals |
| `cycles` | scheduled-window, inactivity and sequence segmentation; ambiguity flags; schedule grid |
| `features` | cycle table (sum vs elapsed), comparability, concurrency, maintenance context |
| `baseline` | anchor selection, baseline windows, robust statistics, frozen baseline |
| `inference` | Welch, Mann–Whitney, effect sizes, block bootstrap, HAC tests, ACF, multiplicity correction |
| `maintenance` | coverage checks, before/after analysis, degradation % metric |
| `pots` | per-pot deviation, behaviour classes, batch position, localization evidence & hypotheses |
| `spc` | robust z, IQR, I-MR, EWMA, CUSUM, change points, observation vs calendar windows |
| `degradation` | OLS-HAC / Theil–Sen / Huber rates, non-linearity, rolling slope, pattern rules |
| `health` | transparent weighted health index |
| `anomaly` | event robust z, Isolation Forest trained on baseline, diagonal Mahalanobis |
| `modelling` | label sufficiency, past-only features, look-ahead check, chronological evaluation |
| `backtest` | causal replay, alarm statistics, simulation of detection delay |

## Analysing another conveying line

1. Run the notebook once. Section 07 lists data-driven *candidate lines* (source + PLC section + observed
   pot order).
2. Add a `[lines.<id>]` table to `config/lines.toml`, using the candidate as a starting point and
   confirming it against the piping drawings.
3. Set `active_line = "<id>"` (or `ACTIVE_LINE_ID` in section 02) and run all cells.

## Verified facts about the export format (October 2026 exports)

* `;`-separated, decimal comma, a trailing `;` on every data row. Each export holds exactly 4 999 rows
  (ring buffer), so exports of a busy station cover only ~3.5–4 days. There are 3–6 min gaps between
  consecutive exports.
* `STR_DATE` = days since 1990-01-01 (explains 100 % of SCADA dates). `STR_TIME` / `EN_TIME` =
  milliseconds since midnight. `CONV_TIME` = minutes with 0.1 s resolution. `LastAccess[UTC]` = SCADA
  log time − 2 h (CEST).
* `CONV_TIME` is the *final* phase of each event and ends at `EN_TIME`. For source 1100 the implied
  conveying phase always starts after the preceding vessel FILL has ended, and phases never overlap.
* Sending vessel 1100 conveys 5 pots per vessel fill (A015–A011, A010–A006, A005–A001). Cycles start
  at hh:06 every 3 h.
* `FEED_TO = TEST` marks 120 s test conveyings. `NOFU = 1` coincides with repeated "limit" durations
  (e.g. 600 s, 623.5 s). The meaning of `FORC` / `NOFU` is undocumented.

## Data limitations and open configuration items

* The supplied exports cover **4–12 October 2026** only. The 22 March 2026 cleaning lies outside them,
  so maintenance effectiveness, post-cleaning baselines and the previously reported figures cannot yet
  be verified. All baselines are labelled **PROVISIONAL** until exports around the cleaning
  (≈ 15 Mar – 30 Apr 2026) are added to `data/raw/`. No code changes are needed.
* Not exported: material type/quantity, pressures, air flow. Not configured: pipe distances, shared pipe
  sections, maintenance time of day and scope.
* Results are condition-monitoring evidence, **not** blockage diagnoses. Alarm limits require validation
  on longer history before operational use.

## Data handling

Raw SCADA data and every derived output (`data/`, `outputs/`) are git-ignored. The committed notebook
contains no cell outputs. Run it locally to reproduce the results.
