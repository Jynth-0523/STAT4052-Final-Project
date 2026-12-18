source('scripts/common.R')
suppressPackageStartupMessages(library(ggplot2))
theme_set(theme_minimal(base_size=12))
train<-readRDS('data/processed/split_data.rds')$train
# Use training data only.
dir.create('outputs/models',recursive=TRUE,showWarnings=FALSE)
dir.create('outputs/figures',recursive=TRUE,showWarnings=FALSE)
numeric_summary<-do.call(rbind,lapply(c(numeric_vars,'age','customer_value'),function(v){
 x<-train[[v]];data.frame(variable=v,n=sum(!is.na(x)),missing=sum(is.na(x)),
 minimum=min(x,na.rm=TRUE),q25=quantile(x,.25,na.rm=TRUE),median=median(x,na.rm=TRUE),
 mean=mean(x,na.rm=TRUE),q75=quantile(x,.75,na.rm=TRUE),maximum=max(x,na.rm=TRUE),sd=sd(x,na.rm=TRUE))
}))
write_table(numeric_summary,'training_numeric_summary')
category_rates<-do.call(rbind,lapply(factor_vars,function(v){
 do.call(rbind,lapply(levels(train[[v]]),function(l){
  z<-train[train[[v]]==l,];data.frame(variable=v,level=l,n=nrow(z),
   churn=sum(z$churn=='yes'),churn_rate=mean(z$churn=='yes'))
 }))
}))
write_table(category_rates,'training_category_churn_rates')
write_table(as.data.frame(table(age_group=train$age_group,churn=train$churn)),
 'training_original_age_counts')
num_cor<-cor(train[numeric_vars],use='pairwise.complete.obs')
write.csv(num_cor,'outputs/tables/training_numeric_correlations.csv')
corlong<-as.data.frame(as.table(num_cor));names(corlong)<-c('Variable1','Variable2','Correlation')
save_plot('training_correlations',ggplot(corlong,aes(Variable1,Variable2,fill=Correlation))+
 geom_tile()+geom_text(aes(label=sprintf('%.2f',Correlation)),size=3)+
 scale_fill_gradient2(low='#b44a4a',mid='white',high='#31688e',limits=c(-1,1))+
 labs(title='Numeric predictor correlations',subtitle='Training data only',x=NULL,y=NULL)+
 theme(axis.text.x=element_text(angle=45,hjust=1)),9,7)
save_plot('training_category_churn',ggplot(category_rates,aes(level,churn_rate))+
 geom_col(fill='#31688e',width=.65)+geom_text(aes(label=paste0(round(100*churn_rate,1),'%\nn=',n)),vjust=-.25,size=3)+
 facet_wrap(~variable,scales='free_x',ncol=2)+scale_y_continuous(labels=function(x)paste0(round(100*x),'%'),limits=c(0,1))+
 labs(title='Churn rates by customer characteristics',subtitle='Training data only; descriptive associations',x=NULL,y='Churn rate'),9,6)
long_num<-do.call(rbind,lapply(numeric_vars,function(v)data.frame(variable=v,value=train[[v]],churn=train$churn)))
save_plot('training_numeric_distributions',ggplot(long_num,aes(value,fill=churn))+
 geom_histogram(bins=25,position='identity',alpha=.65,na.rm=TRUE)+
 facet_wrap(~variable,scales='free',ncol=3)+scale_fill_manual(values=c(no='#31688e',yes='#d89224'))+
 labs(title='Predictor distributions by churn',subtitle='Training data only; panels use different scales',x=NULL,y='Count'),11,8)
class_counts<-as.data.frame(table(train$churn));names(class_counts)<-c('churn','n')
save_plot('training_class_balance',ggplot(class_counts,aes(churn,n,fill=churn))+
 geom_col(width=.6)+geom_text(aes(label=paste0(n,' (',round(100*n/sum(n),1),'%)')),vjust=-.3)+
 scale_fill_manual(values=c(no='#31688e',yes='#d89224'))+
 labs(title='Training-set class distribution',x='Churn',y='Customers')+theme(legend.position='none'),6,4)

# Use the same grouped folds and balanced accuracy at cutoff 0.5.
# Break ties by AUC, then larger K or smaller mtry.
k_grid<-c(1,3,5,7,9,11,15,21,31,41,61)
mtry_grid<-c(2,3,5,8) # m < p: m = p is bagging, not the lecture's RF setting.
ntree<-1000L
run_cv <- function(d,vars,label){
 scores<-list();predictions<-list();counter<-0L
 for(f in 1:5){
  a<-d[d$fold!=f,];v<-d[d$fold==f,]
  stopifnot(!any(a$profile_group %in% v$profile_group))
  pp<-fit_preprocess(a,vars)
  ax<-apply_preprocess(a,pp,TRUE);vx<-apply_preprocess(v,pp,TRUE)
  au<-apply_preprocess(a,pp,FALSE);vu<-apply_preprocess(v,pp,FALSE)
  store_prediction<-function(model,param,p){
   counter<<-counter+1L
   scores[[counter]]<<-data.frame(scenario=label,fold=f,model=model,parameter=param,
    as.list(metrics(v$churn,p)),check.names=FALSE)
   predictions[[counter]]<<-data.frame(scenario=label,fold=f,row_id=v$row_id,
    profile_group=v$profile_group,y=v$churn,model=model,parameter=param,probability=p)
  }
  g<-glm(y~.,data=data.frame(y=as.integer(a$churn=='yes'),ax),family=binomial(),
   control=glm.control(maxit=100))
  stopifnot(g$converged,all(is.finite(coef(g))),max(coef(summary(g))[,2])<20)
  store_prediction('Logistic regression',0,as.numeric(predict(g,vx,type='response')))
  ak<-knn_matrix(ax);vk<-knn_matrix(vx)
  for(k in k_grid)store_prediction('KNN',k,knn_probability(ak,vk,a$churn,k,10000+f))
  for(m in unique(pmin(mtry_grid,length(vars)))){
   set.seed(20000+f)
   forest<-randomForest(x=au,y=a$churn,ntree=ntree,mtry=m)
   store_prediction('Random forest',m,as.numeric(predict(forest,vu,type='prob')[,'yes']))
  }
  cat(label,'completed fold',f,'\n');flush.console()
 }
 scores<-do.call(rbind,scores);predictions<-do.call(rbind,predictions)
 summary<-do.call(rbind,lapply(split(scores,paste(scores$model,scores$parameter)),function(z){
  data.frame(scenario=label,model=z$model[1],parameter=z$parameter[1],
   mean_balanced_accuracy=mean(z$balanced_accuracy),sd_balanced_accuracy=sd(z$balanced_accuracy),
   mean_accuracy=mean(z$accuracy),mean_recall=mean(z$recall),mean_precision=mean(z$precision),
   mean_ROC_AUC=mean(z$ROC_AUC))
 }))
 best<-do.call(rbind,lapply(model_names,function(m){
  z<-summary[summary$model==m,]
  z<-z[order(-z$mean_balanced_accuracy,-z$mean_ROC_AUC,
    if(m=='KNN')-z$parameter else z$parameter),]
  z[1,,drop=FALSE]
 }))
 list(scores=scores,predictions=predictions,summary=summary,best=best)
}
cv<-run_cv(train,predictor_vars,'primary')
write_table(cv$scores,'cv_fold_metrics');write_table(cv$summary,'cv_tuning_summary')
write_table(cv$predictions,'cv_all_predictions');write_table(cv$best,'cv_selected_models')
selected_k<-cv$best$parameter[cv$best$model=='KNN']
selected_m<-cv$best$parameter[cv$best$model=='Random forest']
oof<-do.call(rbind,lapply(model_names,function(m){
 z<-cv$predictions[cv$predictions$model==m & cv$predictions$parameter==cv$best$parameter[cv$best$model==m],]
 stopifnot(nrow(z)==nrow(train),!anyDuplicated(z$row_id));z
}))
write_table(oof,'cv_selected_predictions')
save_plot('cv_tuning',ggplot(cv$summary[cv$summary$model!='Logistic regression',],
 aes(parameter,mean_balanced_accuracy,color=model))+
 geom_line()+geom_point(size=2)+
 geom_errorbar(aes(ymin=mean_balanced_accuracy-sd_balanced_accuracy,
 ymax=mean_balanced_accuracy+sd_balanced_accuracy),width=.5)+
 facet_wrap(~model,scales='free_x')+scale_color_manual(values=colors)+
 labs(title='Hyperparameter selection within training data',subtitle='Five grouped folds; error bars = 1 fold SD',
 x='K for KNN / mtry for random forest',y='Mean balanced accuracy')+theme(legend.position='none'),10,5)
fit<-fit_models(train,selected_k,selected_m,ntree)
write_table(data.frame(variable=fit$preprocess$num,imputation_median=fit$preprocess$med,
 mean=fit$preprocess$mean,sd=fit$preprocess$sd),'training_preprocessing_parameters')
coef_table<-coef(summary(fit$glm));z<-qnorm(.975)
or<-data.frame(term=rownames(coef_table),coefficient=coef_table[,1],standard_error=coef_table[,2],
 odds_ratio=exp(coef_table[,1]),wald_low=exp(coef_table[,1]-z*coef_table[,2]),
 wald_high=exp(coef_table[,1]+z*coef_table[,2]),p_value=coef_table[,4])
write_table(or,'logistic_odds_ratios_naive_wald')
# Cluster standard errors by predictor profile.
X<-model.matrix(fit$glm);res<-fit$glm$y-fitted(fit$glm)
cluster_scores<-rowsum(X*res,train$profile_group,reorder=FALSE)
G<-nrow(cluster_scores);n<-nrow(X);p<-ncol(X)
bread<-vcov(fit$glm)
robust_vcov<-bread%*%crossprod(cluster_scores)%*%bread * G/(G-1)*(n-1)/(n-p)
robust_se<-sqrt(diag(robust_vcov))
or$cluster_standard_error<-robust_se
or$cluster_low<-exp(or$coefficient-z*robust_se);or$cluster_high<-exp(or$coefficient+z*robust_se)
or$cluster_p_value<-2*pnorm(-abs(or$coefficient/robust_se))
write_table(or,'logistic_odds_ratios_cluster_robust')
diag_glm<-data.frame(converged=fit$glm$converged,design_rank=qr(X)$rank,design_columns=ncol(X),
 min_fitted=min(fitted(fit$glm)),max_fitted=max(fitted(fit$glm)),
 condition_number=kappa(X),profiles=G)
write_table(diag_glm,'logistic_diagnostics')
imp<-as.data.frame(importance(fit$rf));imp$variable<-rownames(imp);rownames(imp)<-NULL
write_table(imp,'random_forest_importance')
oob<-data.frame(trees=seq_len(ntree),fit$rf$err.rate,check.names=FALSE)
write_table(oob,'random_forest_oob_curve')
write_table(data.frame(model='Random forest OOB (diagnostic only)',as.list(metrics(train$churn,
 fit$rf$votes[,'yes']))),'random_forest_oob_metrics')
save_plot('random_forest_oob',ggplot(oob,aes(trees,OOB))+geom_line(color=colors['Random forest'])+
 labs(title='Random forest OOB error',subtitle='Row-bootstrap diagnostic; repeated profiles may make OOB error optimistic',
 x='Number of trees',y='OOB classification error'),8,5)
save_plot('random_forest_importance',ggplot(imp,aes(reorder(variable,MeanDecreaseGini),MeanDecreaseGini))+
 geom_col(fill=colors['Random forest'])+coord_flip()+
 labs(title='Random forest variable importance',subtitle='Mean decrease in Gini; importance does not imply causation',
 x=NULL,y='Mean decrease in Gini'),8,6)

# Check how much prediction depends on status by leaving it out.
cv_no_status<-run_cv(train,setdiff(predictor_vars,'status'),'without_status')
write_table(cv_no_status$summary,'sensitivity_without_status_tuning')
write_table(cv_no_status$best,'sensitivity_without_status_selected')
write_table(cv_no_status$scores,'sensitivity_without_status_fold_metrics')

# Learning curves keep the settings chosen by full-training CV.
# Sample whole groups within each training fold; these are descriptive curves.
learning<-list();idx<-0L
for(f in 1:5){
 a<-train[train$fold!=f,];v<-train[train$fold==f,]
 set.seed(30000+f);groups<-sample(unique(a$profile_group))
 for(frac in c(.25,.5,.75,1)){
  sub<-a[a$profile_group %in% head(groups,ceiling(length(groups)*frac)),]
  smallfit<-fit_models(sub,selected_k,selected_m,ntree,seed=40000+f,strict=FALSE)
  pr<-predict_models(smallfit,v)
  for(m in model_names){
   valid<-all(is.finite(pr[,m]))
   met<-if(valid)metrics(v$churn,pr[,m])else setNames(rep(NA_real_,12),names(metrics(v$churn,rep(0,nrow(v)))))
   idx<-idx+1L;learning[[idx]]<-data.frame(fold=f,fraction=frac,
    training_rows=nrow(sub),model=m,stable_fit=valid,as.list(met))
  }
 }
 cat('Learning curves completed fold',f,'\n');flush.console()
}
learning<-do.call(rbind,learning);write_table(learning,'learning_curve_fold_metrics')
lc<-do.call(rbind,lapply(split(learning,paste(learning$fraction,learning$model)),function(z){
 data.frame(fraction=z$fraction[1],model=z$model[1],training_rows=mean(z$training_rows),
  balanced_accuracy=if(any(z$stable_fit))mean(z$balanced_accuracy,na.rm=TRUE)else NA_real_,
  sd_balanced_accuracy=sd(z$balanced_accuracy,na.rm=TRUE),usable_folds=sum(z$stable_fit))
}))
write_table(lc,'learning_curve_summary')
save_plot('learning_curves',ggplot(lc,aes(training_rows,balanced_accuracy,color=model))+
 geom_line()+geom_point(size=2)+
 geom_errorbar(aes(ymin=balanced_accuracy-sd_balanced_accuracy,
 ymax=balanced_accuracy+sd_balanced_accuracy),width=35)+scale_color_manual(values=colors)+
 labs(title='Training-only learning curves',subtitle='Fixed settings; unstable small-sample logistic fits omitted (see usable_folds)',
 x='Mean number of training rows',y='Validation balanced accuracy',color=NULL),9,5)

saveRDS(list(fit=fit,cv=cv,cv_no_status=cv_no_status,learning=learning,
 selected_k=selected_k,selected_mtry=selected_m,ntree=ntree,
 primary_metric='balanced_accuracy',threshold=.5,seed=40522026,
 predictor_vars=predictor_vars), 'outputs/models/frozen_training_bundle.rds')
writeLines(c('Training completed. Models and preprocessing frozen before test evaluation.',
 paste('K =',selected_k),paste('mtry =',selected_m),paste('ntree =',ntree),
 'Classification threshold = 0.5 for all methods.',
 'Select hyperparameters by mean 5-fold grouped CV balanced accuracy.',
 'No test data used for EDA, tuning, learning curves, or sensitivity comparisons.'),
 'outputs/models/FROZEN_SPECIFICATION.txt')
capture.output(sessionInfo(),file='outputs/sessionInfo.txt')
print(cv$best);print(cv_no_status$best);print(lc)
