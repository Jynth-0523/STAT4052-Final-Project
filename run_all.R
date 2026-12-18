# Run from the project folder: Rscript run_all.R
# Keep variables from one script out of the next.
required <- c('class','randomForest','ggplot2','digest')
missing <- required[!vapply(required,requireNamespace,logical(1),quietly=TRUE)]
if(length(missing))stop('Install missing packages: ',paste(missing,collapse=', '))
if(!file.exists('data/raw/Customer Churn.csv'))stop('Run from the repository root; raw data are included.')
scripts <- c('01_audit_clean_split.R','02_train_analysis.R','03_final_test_evaluation.R',
 '05_improve_logistic.R','06_logistic_followup_evaluation.R','12_course_diagnostics.R','08_report_figures.R','10_postprocessing_audit.R','09_validate_results.R','11_verify_age_pooling.R')
for(s in scripts){
 cat('\nRunning',s,'\n')
 sys.source(file.path('scripts',s),envir=new.env(parent=globalenv()))
}
cat('\nComplete. See outputs/tables, outputs/improvement, and figures.\n')
