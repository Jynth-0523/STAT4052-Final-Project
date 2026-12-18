options(stringsAsFactors=FALSE)
suppressPackageStartupMessages(library(randomForest))
numeric_vars <- c('call_failure','subscription_length','charge_amount','seconds_of_use',
 'frequency_of_use','frequency_of_sms','distinct_called_numbers')
factor_vars <- c('complains','age_band','tariff_plan','status')
predictor_vars <- c(numeric_vars,factor_vars)
model_names <- c('Logistic regression','KNN','Random forest')
colors <- c('Logistic regression'='#31688e','KNN'='#d89224','Random forest'='#26846b')
metrics <- function(y,p,threshold=.5){
 y<-as.integer(y=='yes'); z<-as.integer(p>=threshold)
 tp<-sum(z==1&y==1); tn<-sum(z==0&y==0)
 fp<-sum(z==1&y==0); fn<-sum(z==0&y==1)
 recall<-tp/(tp+fn); specificity<-tn/(tn+fp)
 precision<-if(tp+fp>0)tp/(tp+fp)else NA_real_
 f1<-if(2*tp+fp+fn>0)2*tp/(2*tp+fp+fn)else NA_real_
 n1<-sum(y); n0<-length(y)-n1
 auc<-if(n1*n0>0)(sum(rank(p,ties.method='average')[y==1])-n1*(n1+1)/2)/(n1*n0)else NA_real_
 c(accuracy=(tp+tn)/length(y),balanced_accuracy=(recall+specificity)/2,
 recall=recall,specificity=specificity,precision=precision,F1=f1,ROC_AUC=auc,
 Brier=mean((p-y)^2),TP=tp,FP=fp,FN=fn,TN=tn)
}
# Use this training partition to merge adjacent sparse age groups.
# Require at least two churners and two non-churners per band.
fit_age_pooling <- function(d,min_per_class=2L){
 age<-as.integer(sub('group_','',as.character(d$age_group)))
 stopifnot(all(age %in% 1:5),all(d$churn %in% c('no','yes')))
 bands<-as.list(1:5)
 repeat {
  sparse<-vapply(bands,function(g){
   y<-d$churn[age %in% g]
   sum(y=='no')<min_per_class || sum(y=='yes')<min_per_class
  },logical(1))
  if(!any(sparse)||length(bands)==1L)break
  i<-which(sparse)[1]
  j<-if(i==1L)2L else i-1L
  lo<-min(i,j);hi<-max(i,j)
  bands[[lo]]<-sort(c(bands[[lo]],bands[[hi]]));bands[[hi]]<-NULL
 }
 labels<-vapply(bands,function(g)paste0(if(length(g)==1L)'group_'else'groups_',paste(g,collapse='_')),character(1))
 mapping<-setNames(character(5),paste0('group_',1:5))
 for(i in seq_along(bands))mapping[paste0('group_',bands[[i]])]<-labels[i]
 list(mapping=mapping,levels=labels,min_per_class=min_per_class)
}
apply_age_pooling <- function(d,pooling){
 z<-factor(unname(pooling$mapping[as.character(d$age_group)]),levels=pooling$levels)
 stopifnot(!anyNA(z));z
}
fit_preprocess <- function(d,vars=predictor_vars){
 num<-intersect(vars,numeric_vars)
 med<-vapply(d[num],median,numeric(1),na.rm=TRUE)
 imputed<-d[num]
 for(v in num)imputed[[v]][is.na(imputed[[v]])]<-med[v]
 mu<-vapply(imputed,mean,numeric(1)); sig<-vapply(imputed,sd,numeric(1))
 sig[!is.finite(sig)|sig==0]<-1
 list(vars=vars,num=num,med=med,mean=mu,sd=sig,
  age_pooling=if('age_band' %in% vars)fit_age_pooling(d)else NULL)
}
apply_preprocess <- function(d,pp,scale_numeric=FALSE){
 out<-d[pp$vars]
 if('age_band' %in% pp$vars)out$age_band<-apply_age_pooling(d,pp$age_pooling)
 for(v in pp$num){
  out[[v]][is.na(out[[v]])]<-pp$med[v]
  if(scale_numeric)out[[v]]<-(out[[v]]-pp$mean[v])/pp$sd[v]
 }
 stopifnot(!anyNA(out));out
}
knn_matrix <- function(d){
 # Use 0/1 for binary factors and one column per level otherwise.
 # Leave indicators unscaled.
 pieces<-lapply(names(d),function(v){
  x<-d[[v]]
  if(is.factor(x)){
   if(nlevels(x)==2){z<-matrix(as.numeric(x)-1,ncol=1);colnames(z)<-v}
   else {z<-sapply(levels(x),function(l)as.numeric(x==l));colnames(z)<-paste(v,levels(x),sep='_')}
  }else{z<-matrix(x,ncol=1);colnames(z)<-v}
  z
 })
 do.call(cbind,pieces)
}
knn_probability <- function(train_x,new_x,y,k,seed=4052){
 set.seed(seed)
 pred<-class::knn(train=train_x,test=new_x,cl=y,k=k,prob=TRUE,use.all=TRUE)
 ifelse(pred=='yes',attr(pred,'prob'),1-attr(pred,'prob'))
}
fit_models <- function(d,k,mtry,ntree=1000,vars=predictor_vars,seed=4052,strict=TRUE){
 pp<-fit_preprocess(d,vars)
 scaled<-apply_preprocess(d,pp,TRUE); unscaled<-apply_preprocess(d,pp,FALSE)
 glmdata<-data.frame(y=as.integer(d$churn=='yes'),scaled)
 fit_glm<-glm(y~.,data=glmdata,family=binomial(),control=glm.control(maxit=100))
 glm_valid<-isTRUE(fit_glm$converged) && all(is.finite(coef(fit_glm))) &&
  max(coef(summary(fit_glm))[,2])<20
 if(strict)stopifnot(glm_valid)
 set.seed(seed)
 fit_rf<-randomForest(x=unscaled,y=d$churn,ntree=ntree,mtry=min(mtry,ncol(unscaled)),
  importance=TRUE,keep.forest=TRUE)
 list(preprocess=pp,glm=fit_glm,glm_valid=glm_valid,knn_x=knn_matrix(scaled),knn_y=d$churn,k=k,
  rf=fit_rf,mtry=mtry,ntree=ntree)
}
predict_models <- function(fit,new_data){
 scaled<-apply_preprocess(new_data,fit$preprocess,TRUE)
 unscaled<-apply_preprocess(new_data,fit$preprocess,FALSE)
 out<-cbind(if(fit$glm_valid)as.numeric(predict(fit$glm,newdata=scaled,type='response'))else rep(NA_real_,nrow(new_data)),
  knn_probability(fit$knn_x,knn_matrix(scaled),fit$knn_y,fit$k),
  as.numeric(predict(fit$rf,newdata=unscaled,type='prob')[,'yes']))
 colnames(out)<-model_names
 if(fit$glm_valid)stopifnot(all(is.finite(out)))else stopifnot(all(is.finite(out[,2:3])))
 stopifnot(all(out>=0&out<=1,na.rm=TRUE));out
}
write_table <- function(x,name)write.csv(x,file.path('outputs/tables',paste0(name,'.csv')),row.names=FALSE,na='')
save_plot <- function(name,plot,width=8,height=5){
 ggplot2::ggsave(file.path('outputs/figures',paste0(name,'.png')),plot,
  width=width,height=height,dpi=180,bg='white')
}
