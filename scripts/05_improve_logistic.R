# Select logistic extensions using training data.
# Later test-set results are exploratory because the test set was already used.
source('scripts/common.R')
suppressPackageStartupMessages(library(ggplot2))
theme_set(theme_minimal(base_size=12))
train<-readRDS('data/processed/split_data.rds')$train
outdir<-'outputs/improvement'
for(d in c('tables','figures','models'))dir.create(file.path(outdir,d),recursive=TRUE,showWarnings=FALSE)
put<-function(x,n)write.csv(x,file.path(outdir,'tables',paste0(n,'.csv')),row.names=FALSE,na='')
threshold_grid<-sort(unique(c(seq(.05,.5,.025),.5)))
log_vars<-c('call_failure','seconds_of_use','frequency_of_use','frequency_of_sms','distinct_called_numbers')
quadratic_vars<-c('subscription_length','seconds_of_use','frequency_of_use','frequency_of_sms')
interaction_terms<-c('complains:seconds_of_use','call_failure:frequency_of_use',
 'subscription_length:seconds_of_use')
specs<-list(
 raw_main=list(log=FALSE,quadratic=FALSE,interaction=FALSE),
 log_main=list(log=TRUE,quadratic=FALSE,interaction=FALSE),
 raw_quadratic=list(log=FALSE,quadratic=TRUE,interaction=FALSE),
 log_quadratic=list(log=TRUE,quadratic=TRUE,interaction=FALSE),
 log_interactions=list(log=TRUE,quadratic=FALSE,interaction=TRUE),
 log_quadratic_interactions=list(log=TRUE,quadratic=TRUE,interaction=TRUE))
writeLines(c('Exploratory logistic protocol defined after the original test evaluation; no new data split.',
 'Six candidate binomial-logit models; no neural networks, boosting, or extra model families.',
 'Five fixed outer training folds; four grouped inner folds for model/threshold selection.',
 'Primary selection metric: balanced accuracy. Ties: fewer terms, higher accuracy, higher AUC.',
 'Threshold ties: higher accuracy, then closer to 0.5.',
 paste('Threshold grid:',paste(threshold_grid,collapse=', ')),
 'Log1p applies only to call failures and the four usage count/duration measures.',
 'Quadratics apply to subscription length, call seconds, call frequency and SMS frequency.',
 paste('Interactions:',paste(interaction_terms,collapse='; ')),
 'Age pooling, imputation and standardization are fitted within each training partition; log transformations are fixed.',
 'A numerically unstable fit is excluded: nonconvergence, nonfinite coefficients, rank deficiency or SE >=20.',
 'No model is chosen by its existing test-set score.'),file.path(outdir,'PROTOCOL.txt'))
spec_table<-do.call(rbind,lapply(names(specs),function(n){
 s<-specs[[n]];data.frame(candidate=n,log1p=s$log,quadratic=s$quadratic,interactions=s$interaction,
 formula=paste('y ~',paste(c(predictor_vars,
  if(s$quadratic)paste0('I(',quadratic_vars,'^2)'),
  if(s$interaction)interaction_terms),collapse=' + ')))
}))
put(spec_table,'candidate_specifications')

prepare_fit<-function(d,spec){
 x<-d[predictor_vars]
 age_pooling<-fit_age_pooling(d)
 x$age_band<-apply_age_pooling(d,age_pooling)
 med<-vapply(x[numeric_vars],median,numeric(1),na.rm=TRUE)
 for(v in numeric_vars)x[[v]][is.na(x[[v]])]<-med[v]
 if(spec$log)for(v in log_vars)x[[v]]<-log1p(x[[v]])
 mu<-vapply(x[numeric_vars],mean,numeric(1));sig<-vapply(x[numeric_vars],sd,numeric(1))
 sig[!is.finite(sig)|sig==0]<-1
 for(v in numeric_vars)x[[v]]<-(x[[v]]-mu[v])/sig[v]
 list(x=x,median=med,mean=mu,sd=sig,log=spec$log,age_pooling=age_pooling)
}
prepare_apply<-function(d,pp){
 x<-d[predictor_vars]
 x$age_band<-apply_age_pooling(d,pp$age_pooling)
 for(v in numeric_vars)x[[v]][is.na(x[[v]])]<-pp$median[v]
 if(pp$log)for(v in log_vars)x[[v]]<-log1p(x[[v]])
 for(v in numeric_vars)x[[v]]<-(x[[v]]-pp$mean[v])/pp$sd[v]
 x
}
fit_logistic<-function(d,name){
 pp<-prepare_fit(d,specs[[name]])
 form<-as.formula(spec_table$formula[spec_table$candidate==name])
 warns<-character()
 fit<-tryCatch(withCallingHandlers(glm(form,data=data.frame(y=as.integer(d$churn=='yes'),pp$x),
  family=binomial(),control=glm.control(maxit=100)),warning=function(w){
   warns<<-c(warns,conditionMessage(w));invokeRestart('muffleWarning')
  }),error=function(e)e)
 if(inherits(fit,'error'))return(list(valid=FALSE,reason=conditionMessage(fit),candidate=name))
 se<-coef(summary(fit))[,2]
 valid<-isTRUE(fit$converged)&&all(is.finite(coef(fit)))&&all(is.finite(se))&&
  max(se)<20&&fit$rank==length(coef(fit))
 list(valid=valid,fit=fit,pp=pp,candidate=name,max_se=max(se),warnings=paste(unique(warns),collapse='; '),
  reason=if(valid)'stable'else'unstable or rank deficient',terms=length(coef(fit)))
}
predict_logistic<-function(fit,d){
 stopifnot(fit$valid)
 p<-as.numeric(predict(fit$fit,newdata=prepare_apply(d,fit$pp),type='response'))
 stopifnot(all(is.finite(p)),all(p>=0&p<=1));p
}
# Load the grouping function without repeating the split.
audit_code<-parse('scripts/01_audit_clean_split.R')
fun_idx<-which(vapply(audit_code,function(e)is.call(e)&&identical(e[[1]],as.name('<-'))&&
 identical(e[[2]],as.name('assign_groups')),logical(1)))
stopifnot(length(fun_idx)==1);eval(audit_code[[fun_idx]])
cv_probabilities<-function(d,folds){
 pred<-matrix(NA_real_,nrow(d),length(specs),dimnames=list(NULL,names(specs)))
 diagnostics<-list();j<-0L
 for(f in sort(unique(folds))){
  a<-d[folds!=f,];v<-d[folds==f,]
  stopifnot(!any(a$profile_group %in% v$profile_group))
  for(n in names(specs)){
   fitted<-fit_logistic(a,n)
   j<-j+1L;diagnostics[[j]]<-data.frame(fold=f,candidate=n,valid=fitted$valid,
    max_se=if(is.null(fitted$max_se))NA_real_ else fitted$max_se,
    reason=fitted$reason,warnings=if(is.null(fitted$warnings))''else fitted$warnings)
   if(fitted$valid)pred[folds==f,n]<-predict_logistic(fitted,v)
  }
 }
 list(pred=pred,diagnostics=do.call(rbind,diagnostics))
}
threshold_scores<-function(y,p,name,terms){
 if(any(!is.finite(p)))return(NULL)
 do.call(rbind,lapply(threshold_grid,function(t){
  data.frame(candidate=name,threshold=t,terms=terms,as.list(metrics(y,p,t)))
 }))
}
choose_threshold<-function(z){
 z[order(-z$balanced_accuracy,-z$accuracy,abs(z$threshold-.5)),][1,,drop=FALSE]
}
rank_candidates<-function(y,p){
 details<-list();best<-list()
 for(n in colnames(p)){
  terms<-13+4*as.integer(specs[[n]]$quadratic)+3*as.integer(specs[[n]]$interaction)
  details[[n]]<-threshold_scores(y,p[,n],n,terms)
  if(!is.null(details[[n]]))best[[n]]<-choose_threshold(details[[n]])
 }
 stopifnot(length(best)>0)
 best<-do.call(rbind,best)
 best<-best[order(-best$balanced_accuracy,best$terms,-best$accuracy,-best$ROC_AUC),]
 list(ranking=best,grid=do.call(rbind,details))
}

# Tune in the inner folds and evaluate in the outer fold.
nested_preds<-list();nested_choices<-list();nested_diag<-list();counter<-0L
for(f in 1:5){
 a<-train[train$fold!=f,];v<-train[train$fold==f,]
 inner<-assign_groups(a$profile_group,a$churn,rep(.25,4),55000+f)
 inner_cv<-cv_probabilities(a,inner)
 nested_diag[[f]]<-data.frame(outer_fold=f,inner_cv$diagnostics)
 ranked<-rank_candidates(a$churn,inner_cv$pred)
 put(ranked$grid,paste0('nested_inner_threshold_grid_fold_',f))
 # Check fit stability using only the outer training data.
 selected<-NULL
 for(i in seq_len(nrow(ranked$ranking))){
  choice<-ranked$ranking[i,];fit<-fit_logistic(a,choice$candidate)
  if(fit$valid){selected<-choice;break}
 }
 stopifnot(!is.null(selected))
 baseline<-fit_logistic(a,'raw_main');stopifnot(baseline$valid)
 baseline_choice<-choose_threshold(ranked$grid[ranked$grid$candidate=='raw_main',])
 stopifnot(nrow(baseline_choice)==1)
 p<-predict_logistic(fit,v);p0<-predict_logistic(baseline,v)
 configurations<-list(
  list(label='Baseline logistic: 0.5',prob=p0,t=.5),
  list(label='Baseline logistic: tuned threshold',prob=p0,t=baseline_choice$threshold),
  list(label='Selected logistic: 0.5',prob=p,t=.5),
  list(label='Selected logistic: tuned threshold',prob=p,t=selected$threshold))
 for(c in configurations){
  counter<-counter+1L;nested_preds[[counter]]<-data.frame(row_id=v$row_id,
   profile_group=v$profile_group,outer_fold=f,actual=v$churn,variant=c$label,
   probability=c$prob,threshold=c$t,predicted=ifelse(c$prob>=c$t,'yes','no'))
 }
 nested_choices[[f]]<-data.frame(outer_fold=f,selected,baseline_threshold=baseline_choice$threshold)
 cat('Nested training CV finished outer fold',f,'candidate',selected$candidate,
  'threshold',selected$threshold,'\n');flush.console()
}
nested_preds<-do.call(rbind,nested_preds)
put(nested_preds,'nested_cv_predictions');put(do.call(rbind,nested_choices),'nested_cv_choices')
put(do.call(rbind,nested_diag),'nested_inner_fit_diagnostics')
summarize_variable_threshold<-function(z){
 # Apply each outer fold's chosen cutoff.
 data.frame(variant=z$variant[1],as.list(metrics(z$actual,z$probability,z$threshold)))
}
nested_summary<-do.call(rbind,lapply(split(nested_preds,nested_preds$variant),summarize_variable_threshold))
put(nested_summary,'nested_cv_summary')
fold_metrics<-do.call(rbind,lapply(split(nested_preds,paste(nested_preds$variant,nested_preds$outer_fold)),function(z){
 data.frame(outer_fold=z$outer_fold[1],summarize_variable_threshold(z))
}))
put(fold_metrics,'nested_cv_fold_metrics')

# Choose the final model and cutoff using full-training CV.
full_cv<-cv_probabilities(train,train$fold)
put(full_cv$diagnostics,'full_training_fit_diagnostics')
full_rank<-rank_candidates(train$churn,full_cv$pred)
put(full_rank$grid,'training_threshold_grid');put(full_rank$ranking,'training_candidate_ranking')
candidate_default<-do.call(rbind,lapply(names(specs),function(n){
 if(any(!is.finite(full_cv$pred[,n])))return(NULL)
 data.frame(candidate=n,as.list(metrics(train$churn,full_cv$pred[,n],.5)))
}))
put(candidate_default,'training_candidates_at_0_5')
final_choice<-NULL
for(i in seq_len(nrow(full_rank$ranking))){
 choice<-full_rank$ranking[i,];final_fit<-fit_logistic(train,choice$candidate)
 if(final_fit$valid){final_choice<-choice;break}
}
stopifnot(!is.null(final_choice),final_fit$valid)
put(final_choice,'selected_logistic_specification')
training_prob<-data.frame(row_id=train$row_id,profile_group=train$profile_group,
 actual=train$churn,full_cv$pred,check.names=FALSE)
put(training_prob,'training_candidate_oof_predictions')

# Use the same cutoff rule for all models; keep K and mtry fixed.
prior_oof<-read.csv('outputs/tables/cv_selected_predictions.csv',check.names=FALSE)
calibration<-list(data.frame(model='Improved logistic',candidate=final_choice$candidate,
 threshold=final_choice$threshold))
for(m in c('Logistic regression','KNN','Random forest')){
 z<-prior_oof[prior_oof$model==m,]
 tuned<-choose_threshold(threshold_scores(z$y,z$probability,m,0))
 calibration[[length(calibration)+1]]<-data.frame(model=m,candidate='original_fitted_model',threshold=tuned$threshold)
}
calibration<-do.call(rbind,calibration);put(calibration,'all_models_training_selected_thresholds')
ct<-coef(summary(final_fit$fit))
put(data.frame(term=rownames(ct),estimate=ct[,1],standard_error=ct[,2],z_value=ct[,3],
 p_value=ct[,4]),'selected_logistic_coefficients')
put(data.frame(variable=numeric_vars,median=final_fit$pp$median,mean=final_fit$pp$mean,
 sd=final_fit$pp$sd,log1p=final_fit$pp$log & numeric_vars %in% log_vars),'selected_logistic_preprocessing')
saveRDS(list(fit=final_fit,choice=final_choice,calibration=calibration,
 nested_predictions=nested_preds,full_cv=full_cv,specifications=spec_table,
 threshold_grid=threshold_grid,train_row_ids=train$row_id,log_variables=log_vars,
 numeric_variables=numeric_vars),file.path(outdir,'models/frozen_improvement.rds'))
writeLines(c('Frozen using only the original training partition.',
 paste('Candidate:',final_choice$candidate),paste('Threshold:',final_choice$threshold),
 paste('Formula:',spec_table$formula[spec_table$candidate==final_choice$candidate]),
 'Do not change this choice after the exploratory follow-up evaluation.'),file.path(outdir,'models/FROZEN_SPECIFICATION.txt'))

ggsave(file.path(outdir,'figures/nested_cv_comparison.png'),
 ggplot(nested_summary,aes(reorder(variant,balanced_accuracy),balanced_accuracy))+
 geom_col(fill='#31688e',width=.65)+coord_flip()+
 geom_text(aes(label=sprintf('%.1f%%',100*balanced_accuracy)),hjust=-.12,size=4)+
 scale_y_continuous(limits=c(0,1),labels=function(x)paste0(round(100*x),'%'))+
 labs(title='Logistic improvement: nested training cross-validation',
 subtitle='Outer predictions separate model changes from threshold changes',x=NULL,y='Balanced accuracy'),
 width=10,height=5,dpi=180,bg='white')
plotgrid<-full_rank$grid[full_rank$grid$candidate %in% unique(c('raw_main',final_choice$candidate)),]
ggsave(file.path(outdir,'figures/threshold_tradeoff.png'),
 ggplot(plotgrid,aes(threshold,balanced_accuracy,color=candidate))+geom_line(linewidth=.9)+
 geom_vline(xintercept=.5,linetype='dashed',color='grey50')+
 labs(title='Threshold selection using training OOF predictions',
 subtitle='Selection scores; not an independent test estimate',x='Classification threshold',y='Balanced accuracy',color=NULL),
 width=9,height=5,dpi=180,bg='white')
print(nested_summary);print(full_rank$ranking);print(final_choice)
