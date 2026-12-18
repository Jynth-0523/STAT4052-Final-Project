# Check age pooling in each training partition.
source('scripts/common.R')
d<-readRDS('data/processed/split_data.rds')
audit_code<-parse('scripts/01_audit_clean_split.R')
fun_idx<-which(vapply(audit_code,function(e)is.call(e)&&identical(e[[1]],as.name('<-'))&&
 identical(e[[2]],as.name('assign_groups')),logical(1)))
stopifnot(length(fun_idx)==1L);eval(audit_code[[fun_idx]])
records<-list()
audit_partition<-function(a,v,name){
 stopifnot(!any(a$row_id %in% v$row_id))
 pooling<-fit_age_pooling(a)
 pp<-fit_preprocess(a)
 x<-apply_preprocess(v,pp,FALSE)
 # Changing validation labels must leave encoded predictors unchanged.
 altered<-v;altered$churn<-factor(ifelse(v$churn=='yes','no','yes'),levels=c('no','yes'))
 stopifnot(identical(x,apply_preprocess(altered,pp,FALSE)))
 counts<-table(apply_age_pooling(a,pooling),a$churn)
 stopifnot(all(counts>=2L))
 records[[length(records)+1L]]<<-data.frame(partition=name,fitting_rows=nrow(a),
  validation_rows=nrow(v),mapping=paste(paste(names(pooling$mapping),pooling$mapping,sep='='),collapse=';'),
  matches_original_encoding=all(as.character(x$age_band)==as.character(v$age_band)),
  validation_label_invariance=TRUE,minimum_class_count=min(counts))
}
audit_partition(d$train,d$test,'full_training_to_test')
for(f in 1:5){
 a<-d$train[d$train$fold!=f,];v<-d$train[d$train$fold==f,]
 audit_partition(a,v,paste0('outer_',f))
 inner<-assign_groups(a$profile_group,a$churn,rep(.25,4),55000+f)
 for(i in 1:4)audit_partition(a[inner!=i,],a[inner==i,],paste0('outer_',f,'_inner_',i))
 set.seed(30000+f);groups<-sample(unique(a$profile_group))
 for(frac in c(.25,.5,.75,1)){
  sub<-a[a$profile_group %in% head(groups,ceiling(length(groups)*frac)),]
  audit_partition(sub,v,paste0('learning_',f,'_',frac))
 }
}
records<-do.call(rbind,records)
write_table(records,'age_pooling_partition_audit')
stopifnot(nrow(records)==46L,all(records$matches_original_encoding))
cat('PASS: 46 fitting-design checks; age maps use fitting labels only; all match the original bands.\n')
