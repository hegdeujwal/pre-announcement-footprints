# Where each paper number comes from

The paper (`paper/docx-version/paper.docx`, round 3) quotes numbers from
the files in this folder. This page maps each section, table and figure to
the file that holds its numbers and the command that writes that file.

- **Files** are relative to `results/`. Each is a committed copy of the same
  path under `data/processed/`. `MANIFEST.md` holds a checksum for each one.
- **Commands** write to `data/processed/`. Run `python scripts/export_results.py`
  afterwards to refresh the copies here. All commands read
  `config/config.yaml`; none takes a hardcoded date or threshold.
- **Holdout runs** need `--reason "..."`. Every opening is appended to
  `footprint-net/holdout/holdout_opened.json`.
- **Test-set runs** need the test split unsealed first
  (`python -m src.pipeline.split --unseal "..."`) and resealed after (`--seal`).

## §4.1–4.2 Data

| Paper number | File (column / row) | Command |
|---|---|---|
| 343,041 stock-sessions; hourly bars = median 79% of daily volume (IQR 68–85%) | `reviewer/hourly_daily_ratio.csv` (row `all`) | `python -m src.pipeline.paper_checks` |
| Last bar does not hold the closing auction; rebalance days, Russell 2026-06-26 cross (Appendix A) | `reviewer/closing_auction.csv` | `python -m src.pipeline.paper_checks` |
| News match: 16,842 filings, 51.4%, 1.0 h; 6,778 events, 64.9% (83.6% sched., 43.8% unsched.), 1.2 h | `reviewer/news_match.csv` | `python -m src.pipeline.paper_checks` |
| 24-hour window: 78.9% matched, 9.9 h median gap | Comment on `news` lookback in `config/config.yaml` (measured when the 3 h window was chosen; no result file) | — |
| Hand check of 100 news matches: 77 correct / 16 wrong / 7 unclear; 11 of the 16 moved a median of 1.8 trading h | `reviewer/ticker_match_summary.csv` | Hand-graded. The judged headlines stay in `data/` (Finnhub content); only the counts are committed |
| Sector ETF instead of SPY: 6,487 vs 6,778 pass; 5,795 both, 983 SPY-only, 692 sector-only | `reviewer/sector_benchmark.csv` (row `all`) | `python -m src.pipeline.sector_benchmark` |
| Split dates (22 Apr / 11 Jun / 1 Aug 2026) | `reviewer/split_boundaries.csv` | `python -m src.pipeline.paper_checks` |
| Table 2 frames and base rates (validation 0.461%, test 0.319%) | `baseline-comparison-val-r2.csv`; `phase10/FINAL-test-evaluation-r2.csv` | `python -m src.baselines.compare` (`--split test` for the test set) |
| Table 2 holdout row: 546 positives (113 / 433) | `reviewer/holdout/comparison_same_hour.csv` | see §6.3 |

## §5 Experimental setup

| Paper number | File | Command |
|---|---|---|
| 27-point gradient-boosting grid, pick 400 / depth 3 / 0.05, tuned validation lift 2.13, grid range 1.47–2.13 | `reviewer/gb_tune.csv` (`all_all_lift`) | `python -m src.baselines.gb_tune` |
| Untuned gradient boosting, validation lift 1.64 | `baseline-comparison-val-r2.csv` (`gradient_boosting`, `all`) | `python -m src.baselines.compare` |
| Time-of-day CUSUM tuned to k = 1.0, η = 1.0 | `baselines.cusum_tod` in `config/config.yaml` (tuning log in `data/logs/`) | `python -m src.baselines.reviewer_review --tune-cusum-tod` |

## §6.1 Event study (Fig. 4)

| Paper number | File | Command |
|---|---|---|
| Median volume z 1.19 (sched.) vs 0.27 (unsched.) in the last bar; 3,053 / 2,484 events | `event-study-trainval.csv` | `python -m src.eval.event_study` |

## §6.2 Sealed test set (Table 4)

| Paper number | File | Command |
|---|---|---|
| Table 4 (except the η = 1.0 row), recall, leads, random-seed range | `phase10/FINAL-test-evaluation-r2.csv`, `phase10/FINAL-test-run-r2.log` (`phase10/CORRECTION-NOTE.md` says which runs are void) | `python -m src.baselines.compare --split test` (run once, 10 Sep 2026) |
| CUSUM η = 1.0 re-scored: 10.10 / 15.07 / 5.69; the η = 1.5 row reproduces Table 4 | `reviewer/cusum_boundary_test.csv` | `python -m src.baselines.cusum_boundary_check` |
| Validation 7.01× pooled, CUSUM precision 0.0323 | `baseline-comparison-val-r2.csv` | `python -m src.baselines.compare` |

## §6.3 Time-of-day control (Table 5, Fig. 5)

| Paper number | File | Command |
|---|---|---|
| Clock-only 6.69× on unscheduled validation filings | `reviewer/val/budget_curve.csv` (`clock_only`, budget 2, `unscheduled`, `view = all_hours`) | `python -m src.baselines.reviewer_review` |
| 89.5% of unscheduled positives on the closing hour; clock-only within-stock AUC 0.877 | `phase10/CORRECTION-NOTE.md` (recorded 2026-10-18; no CSV column) | — |
| Table 5, validation columns | `reviewer/val/comparison_same_hour.csv` (lift); `reviewer/val/lead_time_same_hour.csv` (leads) | `python -m src.baselines.reviewer_review` |
| Table 5, holdout columns; Fig. 5 | `reviewer/holdout/comparison_same_hour.csv`; `reviewer/holdout/lead_time_same_hour.csv` | `python -m src.baselines.reviewer_review --split holdout --reason "..."` |

## §6.4 Deep model vs classical detectors (Table 6, Fig. 6)

| Paper number | File | Command |
|---|---|---|
| Table 6 ratios against raw volume z, CUSUM and stock-only | `reviewer/holdout/lift_ci.csv` | `python -m src.eval.lift_ci data/processed/reviewer/holdout/windows_same_hour.parquet` |
| Table 6 ratios against the time-of-day-adjusted volume z | `reviewer/holdout/lift_ci_tod.csv` | `python -m src.eval.lift_ci <same windows file> --references volume_zscore_tod --out ...` |
| Validation calendar control: ratio 1.10; FootprintNet-p vs calendar 1.13 (1.04–1.22) | `reviewer/val/lift_ci_calendar.csv` | `python -m src.eval.lift_ci data/processed/reviewer/val/windows_same_hour.parquet --references calendar_weekday_quarter --out ...` |
| Sector-ETF target: 1,108 vs 1,133 holdout events, 972 shared | `holdout/sector_holdout_summary.csv` | `python -m src.pipeline.sector_benchmark --holdout` |
| Sector-ETF target: ratios 1.44, 1.16, 1.39, 1.12, 0.76 | `reviewer/holdout-sector/lift_ci.csv` | `python -m src.baselines.reviewer_review --split holdout --reason "..." --events data/processed/holdout/events-sector.parquet --out-dir data/processed/reviewer/holdout-sector`, then `lift_ci` on its windows file |
| Fig. 6: lift and lead at budgets 0.5–8 | `reviewer/holdout/budget_curve.csv` (`view = closing_bar`) | written by `reviewer_review --split holdout`; figure drawn by `python3 scripts/paper_figures.py` |
| CUSUM exactly 0 on 79% of closing-hour holdout windows; ties above about 3.5 alerts per stock-month; 16.8 false alarms per stock-month at 4 and 8 | `reviewer/holdout/cusum_zero_ties.csv` (`zero_share`, `tie_budget`, `false_alarms_per_stock_month_in_tie`) | `python -m src.eval.cusum_ties` (reads saved review outputs; does not reopen the holdout) |
| Within-stock AUC (0.865, 0.88–0.89, unscheduled 0.50–0.56, upper bound 0.588) | `reviewer/holdout/within_stock_same_hour.csv` | written by `reviewer_review --split holdout` |

## §6.5–6.6 Item types, learning curve, earnings (Fig. 7, Table 7)

| Paper number | File | Command |
|---|---|---|
| Per-item tests with Holm correction (Item 7.01: AUC 0.548, p = 0.046, adjusted 0.23) | `discovery/val/by_item.csv`, `discovery/holdout/by_item.csv` | `python -m src.baselines.discovery_review [--split holdout --reason "..."]` |
| Learning curve 0.846 → 0.870 (Fig. 7) | `discovery/val/learning_curve.csv` | `python -m src.baselines.footprint_train --learning-curve`, then `discovery_review` |
| Table 7 partial Spearman; top-fifth move; direction hit rate | `discovery/val/earnings_leak.csv`, `discovery/holdout/earnings_leak.csv` | `discovery_review` |
| Move cut-offs 1/2/3/5% (111 and 66 holdout events, 451 validation) | `discovery/val/earnings_cutoffs.csv`, `discovery/holdout/earnings_cutoffs.csv` | `discovery_review` |

## §6.7 t0 correction

| Paper number | File | Command |
|---|---|---|
| Precision with filing-time vs news-adjusted t0 (0.0345 → 0.0314, etc.) | `phase10/FINAL-test-evaluation-r2.csv` (both `t0_variant`s) | as Table 4 |

## §6.8 Same-day monitor

| Paper number | File | Command |
|---|---|---|
| 27,875 alerts to 30 Oct 2026; hit rates; ratios 1.71, 2.84, 1.17, 0.56; FootprintNet 1.74, 0.69 | `reviewer/live_vs_chance_paper.csv` | `python -m src.eval.live_vs_chance --out ...` over the paper window |
| Full log to 25 Nov 2026: 53,903 graded alerts, ratio 1.29, stock-only 0.71 | `reviewer/live_vs_chance_full.csv` | `python -m src.eval.live_vs_chance --out ...` |
| The alert log itself | `../live-log/alerts.csv` | written by the monitor (`src/live/`) |
