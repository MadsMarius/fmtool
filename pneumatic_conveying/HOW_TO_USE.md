# How to use

A practical guide for engineers and process operators. For background on the methods, read the Markdown
text in the notebook itself. For the project layout, see `README.md`.

---

## 1. One-time setup (Windows, VS Code)

1. Install Python 3.11 or newer and VS Code with the **Python** and **Jupyter** extensions.
2. Open a terminal in the `pneumatic_conveying` folder and run:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   python -m pytest
   ```

   The last command should end with `38 passed`. If it does not, stop and fix the installation first.
3. Open `pneumatic_conveying_analysis.ipynb` in VS Code. Click **Select Kernel** (top right) and choose the
   `.venv` interpreter.

## 2. Add data

Copy the SCADA exports (`DPS_*_EXPORT_*.csv`, or Parquet files) into `data\raw\`. Sub-folders are fine.

* **Keep older exports.** Byte-identical copies are skipped automatically. The same event appearing in
  two overlapping exports is detected and loaded only once, so adding files is always safe.
* **Export often.** Each export holds only 4 999 rows (about 3.5–4 days per station). If you export less
  often, the period in between is lost.
* **Store the data elsewhere?** Change `raw_data_dir` in `config\schema_mapping.toml`. Use forward slashes
  or double backslashes, e.g. `"D:/SCADA/exports"`.

## 3. Run the analysis

In VS Code, click **Run All**. Always run the whole notebook from the top; do not run single cells out of
order. A full run takes well under a minute for a week of data.

All results are written to `outputs\`:

| Folder / file | Content |
|---|---|
| `outputs\figures\` | all plots as PNG; `23_condition_report.png` is the one-page summary |
| `outputs\datasets\` | cleaned events, cycles, baselines, monitoring results (Parquet + CSV) |
| `outputs\reports\` | result tables (Parquet + CSV), `summary.json`, `frozen_baseline_<line>.json` |
| `outputs\_ERROR.txt` | non-fatal warnings from the run (missing data, coverage gaps, …) |

## 4. Read the results — where to look

For a quick status check, read these in order:

1. **Section 23** – the condition report figure and the **KPI table**.
2. **Section 24** – *Findings for the analysed data*. This text is generated from the results, so it is
   always up to date.
3. **`outputs\_ERROR.txt`** – check that nothing important is missing.

For a deeper look:

| Question | Section |
|---|---|
| Did all files load? Is any data missing? | 03, 05 (coverage table) |
| Which records were flagged and why? | 06 |
| Are all cycles complete? | 10, 11 (availability heatmap) |
| Is the line slower than its reference? | 14, 17 |
| Which pots changed? | 15 |
| Where in the pipe could the problem be? | 16 |
| Is it getting worse, and how fast? | 18 |
| Are other lines affected too (common cause)? | 11 (fleet context), 14 (all-lines table) |
| How well did a cleaning work? | 12 (needs data covering the cleaning) |

### How to interpret the main signals

| Signal | Meaning | Suggested action |
|---|---|---|
| Health index ≥ 80 (*normal*) | close to the reference | none |
| Health index 60–80 (*watch*) | noticeably slower or more variable | look at sections 15–17, check other lines |
| Health index < 60 (*investigate*) | clearly worse than the reference | engineering review |
| CUSUM / EWMA "up" alarm | sustained increase in cycle total | confirm it lasts for more than one day |
| Single robust-z alarm | one unusual cycle | usually just note it |
| Several **neighbouring** pots worse | possible shared pipe section | compare with the piping drawing |
| **All lines at the station** slower | likely common cause | check compressed air and material **before** cleaning pipes |

> The **baseline label matters**. "PROVISIONAL baseline" means the reference is simply the start of the
> available data, not a freshly cleaned line. Treat results against a provisional baseline as relative
> comparisons only.
>
> None of the outputs is a blockage diagnosis. Always confirm by inspection or measurement.

## 5. Routine monitoring workflow

1. Export the latest SCADA data and copy it into `data\raw\`.
2. **Run All**.
3. Check the KPI table, the health index and `_ERROR.txt`.
4. If a sustained alarm appears, check section 11/14 first to see whether other lines moved too. Then
   use sections 15–16 to see which pots are involved.
5. Record any maintenance you carry out (next section). It is what makes later analyses reliable.

## 6. Record a maintenance event

Add a block to `config\maintenance_events.toml`:

```toml
[[events]]
event_id = "M-2026-11-30-A001_A015"
line_id = "A001_A015"
timestamp = 2026-11-30T09:30:00
time_of_day_known = true
affected_pots = ["A013", "A014", "A015"]   # [] = whole line / unknown
affected_sections = []
maintenance_type = "pipe_cleaning"
cleaning_or_replacement = "cleaning"
notes = "Build-up found between vessel and A013 branch, approx. 2 kg removed."
effectiveness_verified = false
reference_period_start = 2026-12-01T00:00:00
reference_period_end = 2026-12-05T23:59:59
```

Once the exports cover at least 12 comparable cycles after the event, the notebook automatically does
three things:

* **Section 13** uses the newest such event as the healthy (post-maintenance) baseline instead of a
  provisional one.
* **Section 12** measures the before/after effect.
* **Section 19** measures how much of the improvement has been lost.

Record the time of day and what was actually found. These records become the labels needed for
predictive maintenance later.

## 7. Analyse another conveying line

1. Run the notebook once and look at the **candidate lines** table in section 07. It shows source,
   section, number of pots and the observed conveying order.
2. Copy the `[lines.A001_A015]` block in `config\lines.toml` and adapt it:
   * `source_ids`, `section_ids`, `export_group`;
   * `expected_order` (first pot conveyed first) and `pots_closest_to_furthest`;
   * `[...schedule]`: `reference_cycle_start` and `expected_cycle_interval_hours`;
   * `expected_pots_per_cycle` = number of pots.
3. Set `active_line = "<new id>"` at the top of `lines.toml`, or set `ACTIVE_LINE_ID` in section 02.
4. **Run All** and check section 08. All three segmentation methods should agree, and
   *ambiguous ownership* should be 0.

Fill in `distances_m` and `shared_pipe_sections` when known; section 16 then uses them.

## 8. Adjusting settings

All statistical settings are in `config\analysis.toml`. The ones you are most likely to change:

| Setting | Effect |
|---|---|
| `[baseline] selected_window` | baseline length, e.g. `"cycles:16"` or `"days:3"` |
| `[pot_analysis] current_window_cycles` | how many recent cycles count as "current" (8 ≈ 1 day) |
| `[spc] cusum_h`, `ewma_lambda`, `ewma_L` | alarm sensitivity (lower `cusum_h` = earlier but more false alarms) |
| `[health_index] w_*` | weight of each health-index component |

Section 22 shows how alarm timing changes with these settings. Do not tighten limits without checking it.

## 9. Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `No loadable export files found` | wrong folder or no CSV/Parquet files | check `raw_data_dir` and the file names |
| `SchemaMappingError ... Configured raw columns not present` | the export columns changed | update `[columns]` in `schema_mapping.toml` |
| `Resolve mapping conflicts` | data content contradicts the mapping | compare the table in section 04 with the config |
| `Configured epoch ... is not supported by the data` | the date encoding changed | see the epoch table in section 05; update `start_date_epoch` |
| `ConfigurationError` | typo or inconsistency in a `.toml` file | read the message; it names the file and the field |
| `ModuleNotFoundError: conveying` | notebook opened outside the project folder | open it from the `pneumatic_conveying` folder |
| *0 comparable cycles* | wrong line configuration or schedule | check sections 07–10 |
| Tests fail in the last cell | code or package versions changed | run `python -m pytest` in the terminal for details |

## 10. Data handling

Raw exports and all outputs contain plant data. `data/` and `outputs/` are excluded from git. Do not
commit or share them unless that is allowed. Before committing the notebook, clear its outputs:
`jupyter nbconvert --clear-output --inplace pneumatic_conveying_analysis.ipynb`.
