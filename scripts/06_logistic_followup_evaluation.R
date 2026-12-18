# Evaluate the training-selected extension on the reused test set.
# These results are exploratory.
source('scripts/common.R')
suppressPackageStartupMessages(library(ggplot2))
theme_set(theme_minimal(base_size=12))
outdir<-'outputs/improvement'
put<-function(x,n)write.csv(x,file.path(outdir,'tables',paste0(n,'.csv')),row.names=FALSE,na='')
stopifnot(file.exists(file.path(outdir,'models/FROZEN_SPECIFICATION.txt')))
b<-readRDS(file.path(outdir,'models/frozen_improvement.rds'))
d<-readRDS('data/processed/split_data.rds')
stopifnot(identical(b$train_row_ids,d$train$row_id))
test<-d$test;pp<-b$fit$pp
x<-test[predictor_vars]
 x$age_band<-apply_age_pooling(test,pp$age_pooling)
for(v in b$numeric_variables)x[[v]][is.na(x[[v]])]<-pp$median[v]
if(pp$log)for(v in b$log_variables)x[[v]]<-log1p(x[[v]])
for(v in b$numeric_variables)x[[v]]<-(x[[v]]-pp$mean[v])/pp$sd[v]
p<-as.numeric(predict(b$fit$fit,newdata=x,type='response'))
stopifnot(all(is.finite(p)),all(p>=0&p<=1))
original<-read.csv('outputs/tables/test_predictions.csv',check.names=FALSE)
stopifnot(identical(original$row_id,test$row_id),all(original$actual==test$churn))
threshold_for<-function(m)b$calibration$threshold[b$calibration$model==m]
variants<-list(
 list(name='Baseline logistic: 0.5',p=original[['Logistic regression']],threshold=.5),
 list(name='Baseline logistic: tuned threshold',p=original[['Logistic regression']],threshold=threshold_for('Logistic regression')),
 list(name='Improved logistic: 0.5',p=p,threshold=.5),
 list(name='Improved logistic: tuned threshold',p=p,threshold=b$choice$threshold),
 list(name='KNN: 0.5',p=original[['KNN']],threshold=.5),
 list(name='KNN: tuned threshold',p=original[['KNN']],threshold=threshold_for('KNN')),
 list(name='Random forest: 0.5',p=original[['Random forest']],threshold=.5),
 list(name='Random forest: tuned threshold',p=original[['Random forest']],threshold=threshold_for('Random forest')))
results<-do.call(rbind,lapply(variants,function(z)data.frame(variant=z$name,threshold=z$threshold,
 as.list(metrics(test$churn,z$p,z$threshold)))))
pred<-do.call(rbind,lapply(variants,function(z)data.frame(row_id=test$row_id,
 profile_group=test$profile_group,actual=test$churn,variant=z$name,probability=z$p,
 threshold=z$threshold,predicted=ifelse(z$p>=z$threshold,'yes','no'))))
put(results,'exploratory_test_comparison');put(pred,'exploratory_test_predictions')

# Bootstrap profiles using saved CV predictions; models are not refitted.
nested<-b$nested_predictions
labels<-unique(nested$variant)
reference<-nested[nested$variant==labels[1],]
prob<-sapply(labels,function(m){z<-nested[nested$variant==m,];z$probability[match(reference$row_id,z$row_id)]})
thresholds<-sapply(labels,function(m){z<-nested[nested$variant==m,];z$threshold[match(reference$row_id,z$row_id)]})
groups<-split(seq_len(nrow(reference)),reference$profile_group)
set.seed(55099)
boot<-matrix(NA_real_,2000,length(labels),dimnames=list(NULL,labels))
for(i in 1:nrow(boot)){
 rows<-unlist(groups[sample.int(length(groups),length(groups),replace=TRUE)],use.names=FALSE)
 for(j in seq_along(labels))boot[i,j]<-metrics(reference$actual[rows],prob[rows,j],thresholds[rows,j])['balanced_accuracy']
}
pairs<-list(c('Selected logistic: 0.5','Baseline logistic: 0.5'),
 c('Baseline logistic: tuned threshold','Baseline logistic: 0.5'),
 c('Selected logistic: tuned threshold','Baseline logistic: tuned threshold'),
 c('Selected logistic: tuned threshold','Baseline logistic: 0.5'))
observed<-vapply(seq_along(labels),function(j)metrics(reference$actual,prob[,j],thresholds[,j])['balanced_accuracy'],numeric(1))
names(observed)<-labels
comparisons<-do.call(rbind,lapply(pairs,function(pair){
 bounds<-quantile(boot[,pair[1]]-boot[,pair[2]],c(.025,.975))
 data.frame(comparison=paste(pair,collapse=' minus '),difference=observed[pair[1]]-observed[pair[2]],
 lower95=bounds[1],upper95=bounds[2])
}))
put(comparisons,'nested_cv_paired_balanced_accuracy_differences')

logistic_results<-results[grepl('logistic',results$variant,fixed=TRUE),]
plotdata<-do.call(rbind,lapply(c('accuracy','balanced_accuracy','recall','precision'),function(m){
 data.frame(variant=logistic_results$variant,metric=m,score=logistic_results[[m]])
}))
ggsave(file.path(outdir,'figures/exploratory_logistic_comparison.png'),
 ggplot(plotdata,aes(variant,score,fill=variant))+geom_col(width=.65)+
 geom_text(aes(label=sprintf('%.1f%%',100*score)),hjust=-.15,size=3)+
 coord_flip()+facet_wrap(~metric,ncol=2)+scale_y_continuous(limits=c(0,1.05))+
 labs(title='Logistic follow-up: model changes and threshold changes',
 subtitle='Previously viewed 630-row test partition; exploratory evaluation',x=NULL,y='Score')+
 theme(legend.position='none'),width=12,height=7,dpi=180,bg='white')
writeLines(c('Exploratory follow-up evaluation complete.',
 paste('Frozen improvement SHA256:',digest::digest(file=file.path(outdir,'models/frozen_improvement.rds'),algo='sha256')),
 'The original split, training rows and test rows were not changed.',
 'Candidate specification and classification thresholds were frozen using training CV before this evaluation.',
 'This is not a fresh independent test: the original test results had already been viewed.',
 'No further candidate or threshold adjustments were made after this follow-up.'),
 file.path(outdir,'models/EXPLORATORY_EVALUATION_RECEIPT.txt'))
print(results);print(comparisons)
