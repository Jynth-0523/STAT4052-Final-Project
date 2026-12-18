# R-generated figures

The report figures are provided as 300 dpi PNG files. Run
scripts/08_report_figures.R from the repository root to regenerate them.
The script also exports vector PDF copies.

- figure_01_training_patterns: Figure 1, training complaint/status churn rates.
- figure_02_cv_tuning: Figure 2, KNN apparent training versus CV scores and forest mtry selection.
- figure_03_confusion_matrices: Figure 3, counts and within-class percentages.
- figure_04_test_roc: Figure 4, original test ROC curves.
- figure_05_logistic_odds_ratios: Figure 5, conditional odds ratios and cluster intervals.
- figure_06_rf_importance: Figure 6, random-forest Gini importance.
- figure_07_nested_cv_tradeoff: Figure B1, exploratory nested-CV logistic model/cutoff comparisons.
- figure_A1_rf_oob: Figure A1, forest OOB error versus tree count.
- figure_A2_test_intervals: Figure A2, test metrics and profile-bootstrap intervals.
- figure_A3_learning_curves: Figure A3, training-only fixed-setting learning curves.

Source CSVs are in outputs/tables and outputs/improvement/tables.
Figure 2 bars are CV fold SDs; its dashed training
curve includes each fitting record among its own neighbors. Figure 5 uses
profile-cluster intervals; Figure A2 uses conditional 95% profile-bootstrap
intervals. Figure A3 is descriptive, not a nested model-selection estimate.
