# Diamond price prediction — CMP6202 working project

This AI-assisted starting implementation was prepared using ChatGPT on 3 December 2026. It is not a substitute for the student's own work and verification. Independently execute, understand, adapt and accurately disclose assistance in accordance with the BCU brief.

## Dataset
`data/diamonds.csv` is the unmodified CSV packaged with plotnine. It has 53,940 records and 10 columns. The upstream ggplot2 repository distributes the diamonds data under its MIT license; the plotnine distribution is also MIT-licensed. See `data/SOURCE.md` and the accompanying license notice. The script removes duplicate rows and invalid non-positive dimensions and then samples 5,000 rows reproducibly. Prices are historical USD values, not current appraisals.

## Run on Windows or another platform
1. Install Python 3.13 (the reference run used Python 3.13.5).
2. Open a terminal in this folder.
3. Run `python -m venv .venv`.
4. On Windows, activate with `.venv\Scripts\activate`; on macOS/Linux use `source .venv/bin/activate`.
5. Run `python -m pip install -r requirements.txt`.
6. Run `python analysis.py`. The compact grid may take a few minutes depending on hardware.

## Outputs
- `facts.json`: dataset counts, summary and selected model.
- `training.csv`, `test.csv`: reproducible 80/20 partitions.
- `summary.csv`, `correlations.csv`, `cut_summary.csv`: training-only descriptive statistics.
- `*_cv.csv`: candidate settings and fold scores.
- `metrics.csv`: training, grouped five-fold CV and holdout results.
- `predictions.csv`, `error_by_price.csv`, `importance.csv`: holdout diagnostics.
- PNG plots: distribution, scatter, correlation, comparison, predicted vs actual, permutation importance.

The selected configuration in the reference run is `Forest reduced`, with test MAE $374.15, RMSE $767.84 and R² 0.960914. Model selection uses training CV only. Numerical differences across environments may occur. `run.log` records the reference run.

## Verification checklist
- Confirm raw 53,940 rows, zero missing cells, 146 exact duplicates and 19 remaining invalid rows.
- Confirm 3,999 training and 1,001 test rows, and no reduced predictor-group overlap.
- Check the figures against exported numerical summaries; ensure the target is excluded from predictors.
- Compare actual CV scores and held-out errors; understand the difference between seen and unseen performance.
- Try a new configuration or seed independently and record your own technical findings and reflection. If you change the experiment, update the report to match.

## References
- plotnine: https://plotnine.org/reference/diamonds.html
- ggplot2 data: https://github.com/tidyverse/ggplot2/blob/main/data-raw/diamonds.csv
- ggplot2 license: https://github.com/tidyverse/ggplot2/blob/main/LICENSE.md
- scikit-learn grid search: https://scikit-learn.org/stable/modules/grid_search.html
- Breiman (2001): https://doi.org/10.1023/A:1010933404324
- Hoerl and Kennard (1970): https://doi.org/10.1080/00401706.1970.10488634
- ChatGPT: https://chatgpt.com/ (code and report assistance, 3 December 2026)

## Supplementary validation experiment
After running `python analysis.py`, run `python extended_validation.py`.
The supplementary script reconstructs the corrected 3,999 training rows, evaluates
12 additional forest settings using five grouped folds, and compares the
CV-selected model with the original 24-tree forest on a fresh 1,000-row audit.
The audit excludes reduced predictor profiles present in either original partition and the previously inspected audit (data/previous_audit.csv).
It is an internal validation sample, not an external dataset. The corrected test results supersede the earlier results; the sample was previously examined. The selected 128-tree model has CV MAE $379.84 and
fresh audit MAE $368.91 (original forest: $372.20 on the same audit).
Outputs: `extended_cv.csv`, `extended_audit.csv`, `extended_audit_metrics.csv`,
`extended_facts.json` and `extended_run.log`. The AI-assisted supplementary
script was generated and run on 3 December 2026; independently reproduce it,
review its checks, and record your actual learning before submission.

## Corrected grouping and tests
Both scripts group on carat, depth, table, cut, color and clarity, rather than all nine inputs. This prevents identical reduced profiles crossing the train/test or fold boundaries. Run `python -m unittest -v test_analysis` to check the grouping invariants and a fitted ridge pipeline. The three tests passed in the reference run. The new audit uses seed 2027 and excludes both the original sample and the prior audit. Its MAE improved slightly, but RMSE increased from $701.80 to $705.61. Exact profile separation cannot establish independence of individual stones.
