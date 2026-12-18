# Predicting Telecom Customer Churn

STAT 4052 final project, Jingshi Xu, Wentao Ding.

This repository compares logistic regression, K-nearest neighbors and random
forest using the UCI Iranian Churn dataset. It includes the original 3,150 rows,
the fixed 2,520/630 train/test split, fitted results, and training-only model
selection. The later logistic-development analysis is separated from the
original evaluation because the original test results had already been viewed.

## Report and main results

Read the [final report](STAT4052_Final_Report.pdf) for the full analysis.
The original comparison uses the same 630 test records and cutoff 0.5 for all models:

| Model | Accuracy (%) | Balanced accuracy (%) | Churn recall (%) | AUC |
|---|---:|---:|---:|---:|
| Logistic regression | 88.41 | 66.83 | 35.35 | 0.918 |
| KNN | 94.44 | 91.36 | 86.87 | 0.917 |
| Random forest | 96.35 | 92.08 | 85.86 | 0.985 |

Random forest made 13 fewer false alarms than KNN while missing one additional
churner. Its balanced-accuracy lead was 0.72 percentage points; the paired 95%
interval was -2.88 to 4.13 points. The later logistic and cutoff analyses are
reported separately in Appendix B.

## Run the R analysis

Open this directory as the working directory. Use R 4.4.1 or later and install:

```r
install.packages(c("class", "randomForest", "ggplot2", "digest"))
```

Then run either `Rscript run_all.R` in a terminal or `source("run_all.R")` in R.
The raw CSV is included, so no download, token or private file is needed.
Random seeds are recorded in the scripts. This runs data preparation, model
selection, original test evaluation, logistic development, final figures and
postprocessing overlap audits and numerical validation. It may take several
minutes. Exact recorded package versions are in `outputs/sessionInfo.txt`; seeded results can vary across
R/package versions.

## File guide

| Location | Purpose |
|---|---|
| `run_all.R` | Complete R entry point |
| `scripts/01_audit_clean_split.R` | Audit, cleaning and fixed group-preserving splits |
| `scripts/common.R` | Preprocessing, model fitting, prediction and metrics |
| `scripts/02_train_analysis.R` | Training EDA, CV tuning, fitted models and diagnostics |
| `scripts/03_final_test_evaluation.R` | Original same-test-set comparison and intervals |
| `scripts/05_improve_logistic.R` | Six logistic candidates and nested training CV |
| `scripts/06_logistic_followup_evaluation.R` | Explicitly exploratory follow-up on the existing test set |
| `scripts/08_report_figures.R` | All numbered report figures, PNG and vector PDF |
| `scripts/09_validate_results.R` | Recompute metrics and independently verify row/input overlap |
| `scripts/10_postprocessing_audit.R` | Audit transformed inputs and evaluate overlap-exclusion sensitivity |
| `scripts/11_verify_age_pooling.R` | Verify fold-fitted pooling across primary, nested and learning-curve partitions |
| `scripts/12_course_diagnostics.R` | KNN training/validation curves and original-unit logistic odds-ratio contrast |
| `data/raw/` | Original source CSV and provenance |
| `data/processed/` | Cleaned master, dictionary and fixed train/test data |
| `outputs/tables/` | Original analysis tables and row predictions |
| `outputs/improvement/` | Exploratory logistic tables and models |
| `figures/` | Numbered report figures as 300 dpi PNG files |
| `STAT4052_Final_Report.pdf` | Final searchable report PDF |

The R scripts reproduce the analysis tables and figures. The final report is
provided as `STAT4052_Final_Report.pdf` in the repository root.

## Interpretation and validation

The primary comparison uses threshold 0.5 for all three models. K=1 and mtry=5
were selected by mean five-fold balanced accuracy. Random forest uses 1,000
trees. The final logistic extension uses log(1+x) transformations and four
quadratic terms, without interactions. Threshold tuning is supplementary.
Neither the later test scores nor fitted significance tests were used to select
that extension. The revised pipeline learns adjacent age pooling separately in every fitting
partition, requiring at least two observations of each response class per band.
Script 11 verifies this across 46 fitting-design checks; all recover the original
bands. The correction follows the original evaluation, so it does not provide
a new untouched test sample. The exploratory logistic results are in Appendix B.

A post-hoc audit found five test records in four final-input profiles also seen
in training after age pooling. Excluding them changed primary balanced accuracy
by less than 0.02 percentage points and did not change the ranking. Primary CV
had no exact final-input overlap. Without-status CV had six overlapping
validation records; their exclusion also preserved its ranking. Script 10 saves
all matches and subset metrics. It can reconstruct omitted reduced-model
predictions using the original seeds and checks against the original fold scores.
These exclusions are sensitivity checks of frozen models, not new independent
evaluations, and do not change the original split or primary results.

Group-aware CV is the main tuning evidence. OOB diagnostics can be optimistic
when repeated profiles appear on opposite sides of a row-level bootstrap.
Bootstrap intervals condition on fitted predictions; they do not include all
model-selection uncertainty. The source has no customer identifiers or dates,
so grouping cannot establish which rows represent the same person.

## Source and attribution

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository.
https://doi.org/10.24432/C5JW3Z

Data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw data are unchanged. Cleaning
changes are documented in the report and scripts. The original CSV is included.
Appendix A.5 records the code and result checks performed with OpenAI ChatGPT.
