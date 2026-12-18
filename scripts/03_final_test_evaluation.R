source('scripts/common.R')
suppressPackageStartupMessages(library(ggplot2))
theme_set(theme_minimal(base_size=12))
stopifnot(file.exists('outputs/models/FROZEN_SPECIFICATION.txt'))
bundle<-readRDS('outputs/models/frozen_training_bundle.rds')
split<-readRDS('data/processed/split_data.rds')
test<-split$test
stopifnot(!any(test$profile_group %in% split$train$profile_group))
pr<-predict_models(bundle$fit,test)
predictions<-data.frame(row_id=test$row_id,profile_group=test$profile_group,
 actual=test$churn,pr,check.names=FALSE)
for(m in model_names)predictions[[paste0(m,'_class')]]<-ifelse(pr[,m]>=.5,'yes','no')
write_table(predictions,'test_predictions')
performance<-do.call(rbind,lapply(model_names,function(m)data.frame(model=m,
 as.list(metrics(test$churn,pr[,m])))))
baseline<-data.frame(model='Always predict no churn',as.list(metrics(test$churn,rep(0,nrow(test)))))
write_table(rbind(performance,baseline),'test_metrics')
confusion<-do.call(rbind,lapply(model_names,function(m){
 x<-as.data.frame(table(actual=factor(test$churn,levels=c('no','yes')),
 predicted=factor(ifelse(pr[,m]>=.5,'yes','no'),levels=c('no','yes'))))
 x$model<-m;x
}))
write_table(confusion,'test_confusion_matrices')

# Bootstrap whole test profiles, keeping fitted models fixed.
set.seed(40522028)
groups<-split(seq_len(nrow(test)),test$profile_group)
boot_n<-2000L
metric_names<-c('accuracy','balanced_accuracy','recall','specificity','precision','F1','ROC_AUC','Brier')
boot<-array(NA_real_,dim=c(boot_n,length(model_names),length(metric_names)),
 dimnames=list(NULL,model_names,metric_names))
for(b in seq_len(boot_n)){
 rows<-unlist(groups[sample.int(length(groups),length(groups),replace=TRUE)],use.names=FALSE)
 for(m in model_names)boot[b,m,]<-metrics(test$churn[rows],pr[rows,m])[metric_names]
}
ci<-do.call(rbind,lapply(model_names,function(m)do.call(rbind,lapply(metric_names,function(metric){
 bounds<-quantile(boot[,m,metric],c(.025,.975),na.rm=TRUE)
 data.frame(model=m,metric=metric,estimate=performance[performance$model==m,metric],
  lower95=bounds[1],upper95=bounds[2])
}))))
write_table(ci,'test_metric_group_bootstrap_intervals')
pairs<-list(c('Random forest','KNN'),c('Random forest','Logistic regression'),c('KNN','Logistic regression'))
differences<-do.call(rbind,lapply(pairs,function(pair){
 delta<-boot[,pair[1],'balanced_accuracy']-boot[,pair[2],'balanced_accuracy']
 bounds<-quantile(delta,c(.025,.975))
 data.frame(comparison=paste(pair,collapse=' minus '),
  balanced_accuracy_difference=performance$balanced_accuracy[match(pair[1],performance$model)]-
  performance$balanced_accuracy[match(pair[2],performance$model)],lower95=bounds[1],upper95=bounds[2])
}))
write_table(differences,'test_paired_balanced_accuracy_differences')
# Check equal weight per profile without refitting the models.
profile_weight<-1/as.numeric(table(test$profile_group)[as.character(test$profile_group)])
weighted<-do.call(rbind,lapply(model_names,function(m){
 y<-test$churn=='yes';z<-pr[,m]>=.5;w<-profile_weight
 tp<-sum(w*z*y);fn<-sum(w*(!z)*y);tn<-sum(w*(!z)*(!y));fp<-sum(w*z*(!y))
 data.frame(model=m,accuracy=(tp+tn)/sum(w),balanced_accuracy=(tp/(tp+fn)+tn/(tn+fp))/2,
  recall=tp/(tp+fn),specificity=tn/(tn+fp),precision=tp/(tp+fp))
}))
write_table(weighted,'test_equal_profile_weight_sensitivity')
roc<-do.call(rbind,lapply(model_names,function(m){
 thresholds<-c(Inf,sort(unique(pr[,m]),decreasing=TRUE),-Inf)
 do.call(rbind,lapply(thresholds,function(t){
  z<-pr[,m]>=t;y<-test$churn=='yes'
  data.frame(model=m,false_positive_rate=mean(z[!y]),true_positive_rate=mean(z[y]))
 }))
}))
write_table(roc,'test_roc_coordinates')
save_plot('test_roc_curves',ggplot(roc,aes(false_positive_rate,true_positive_rate,color=model))+
 geom_path(linewidth=.85)+geom_abline(slope=1,intercept=0,linetype='dashed',color='grey60')+
 coord_equal()+scale_color_manual(values=colors)+
 labs(title='Held-out test ROC curves',subtitle='630 customers; grouped holdout; no test-based tuning',
 x='False positive rate',y='True positive rate',color=NULL),7,6)
plotci<-ci[ci$metric %in% c('accuracy','balanced_accuracy','recall','precision'),]
save_plot('test_metric_comparison',ggplot(plotci,aes(model,estimate,color=model))+
 geom_point(size=2.5)+geom_errorbar(aes(ymin=lower95,ymax=upper95),width=.15)+
 facet_wrap(~metric,ncol=2)+scale_color_manual(values=colors)+ylim(0,1)+
 labs(title='Held-out test performance',subtitle='95% intervals from 2,000 predictor-profile bootstrap samples',
 x=NULL,y='Score')+theme(legend.position='none',axis.text.x=element_text(angle=15,hjust=1)),10,7)
save_plot('test_confusion_matrices',ggplot(confusion,aes(predicted,actual,fill=Freq))+
 geom_tile(color='white')+geom_text(aes(label=Freq),size=5)+
 facet_wrap(~model)+scale_fill_gradient(low='#eef3f8',high='#4d8ca8')+
 labs(title='Held-out test confusion matrices',subtitle='Positive class = churn; probability threshold = 0.5',
 x='Predicted churn',y='Actual churn'),10,4)
writeLines(c('Final evaluation completed with the frozen model specifications.',
 paste('Frozen model SHA256:',digest::digest(file='outputs/models/frozen_training_bundle.rds',algo='sha256')),
 paste('Original CSV SHA256:',digest::digest(file='data/raw/Customer Churn.csv',algo='sha256')),
 paste('Test rows:',nrow(test)),paste('Test profiles:',length(groups)),
 'Test outcomes were not used to modify preprocessing, predictors, K, mtry or threshold.',
 'Bootstrap intervals quantify test-sample uncertainty conditional on fitted models.'),
 'outputs/models/TEST_EVALUATION_RECEIPT.txt')
print(rbind(performance,baseline));print(differences);print(weighted)
