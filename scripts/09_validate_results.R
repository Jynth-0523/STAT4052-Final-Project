# Check splits and recalculate scores from saved predictions.
source('scripts/common.R')
d<-readRDS('data/processed/split_data.rds')
stopifnot(nrow(d$train)==2520,nrow(d$test)==630,
 !any(d$train$profile_group %in% d$test$profile_group))
for(f in 1:5)stopifnot(!any(d$train$profile_group[d$train$fold==f] %in%
 d$train$profile_group[d$train$fold!=f]))
check<-function(observed,expected){
 keys<-names(observed)
 stopifnot(all(abs(observed-as.numeric(expected[1,keys]))<1e-10))
}
z<-read.csv('outputs/tables/test_predictions.csv',check.names=FALSE)
m<-read.csv('outputs/tables/test_metrics.csv',check.names=FALSE)
stopifnot(identical(z$row_id,d$test$row_id),all(z$actual==d$test$churn))
for(name in model_names)check(metrics(z$actual,z[[name]]),m[m$model==name,])
for(prefix in c('nested_cv','exploratory_test')){
 p<-read.csv(paste0('outputs/improvement/tables/',prefix,'_predictions.csv'))
 summary_name<-if(prefix=='nested_cv')'nested_cv_summary'else'exploratory_test_comparison'
 s<-read.csv(paste0('outputs/improvement/tables/',summary_name,'.csv'))
 ref<-if(prefix=='nested_cv')d$train else d$test
 for(v in unique(p$variant)){
  a<-p[p$variant==v,]
  stopifnot(nrow(a)==nrow(ref),setequal(a$row_id,ref$row_id),
   all(a$actual==ref$churn[match(a$row_id,ref$row_id)]),
   all(a$predicted==ifelse(a$probability>=a$threshold,'yes','no')))
  check(metrics(a$actual,a$probability,a$threshold),s[s$variant==v,])
 }
}
# Compare processed columns to find matching inputs.
bundle<-readRDS('outputs/models/frozen_training_bundle.rds')
a<-apply_preprocess(d$train,bundle$fit$preprocess,FALSE)
v<-apply_preprocess(d$test,bundle$fit$preprocess,FALSE)
overlap<-vapply(seq_len(nrow(v)),function(i){
 any(Reduce(`&`,lapply(names(a),function(nm)a[[nm]]==v[[nm]][i])))
},logical(1))
audit<-read.csv('outputs/tables/postprocessing_overlap_rows.csv')
reported_ids<-audit$row_id[audit$scenario=='primary' & audit$partition=='test']
stopifnot(setequal(d$test$row_id[overlap],reported_ids),sum(overlap)==5L)
z<-read.csv('outputs/tables/test_predictions.csv',check.names=FALSE)
s<-read.csv('outputs/tables/postprocessing_overlap_test_sensitivity.csv')
for(name in model_names)for(subset in unique(s$subset)){
 keep<-if(subset=='original_test')rep(TRUE,nrow(z))else !overlap
 expected<-s[s$model==name & s$subset==subset,]
 stopifnot(expected$n==sum(keep),expected$churners==sum(z$actual[keep]=='yes'))
 check(metrics(z$actual[keep],z[[name]][keep]),expected)
}
p<-read.csv('outputs/tables/without_status_selected_predictions.csv')
s<-read.csv('outputs/tables/without_status_overlap_cv_fold_metrics.csv')
for(f in 1:5)for(name in model_names)for(subset in unique(s$subset)){
 z<-p[p$fold==f & p$model==name,]
 ids<-audit$row_id[audit$scenario=='without_status' & audit$partition==paste0('cv_fold_',f)]
 keep<-if(subset=='original_cv')rep(TRUE,nrow(z))else !z$row_id %in% ids
 check(metrics(z$y[keep],z$probability[keep]),s[s$fold==f & s$model==name & s$subset==subset,])
}
writeLines(c('PASS: original-age train/test and CV profile groups are disjoint; pooled inputs audited separately.',
 'PASS: all primary test metrics match saved row predictions.',
 'PASS: all nested-CV and exploratory follow-up metrics match saved row predictions.',
 'PASS: five postprocessing test overlaps verified independently; subset metrics match predictions.',
 'PASS: without-status overlap-subset CV metrics match row predictions.'),
 'outputs/report_validation.txt')
cat('All R validation checks passed.\n')
