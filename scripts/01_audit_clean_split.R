# Run from the project root: Rscript scripts/01_audit_clean_split.R
# Check the full file here; use training data for plots and models.
options(stringsAsFactors = FALSE)
dir.create('outputs/tables', recursive=TRUE, showWarnings=FALSE)
dir.create('data/processed', recursive=TRUE, showWarnings=FALSE)
raw <- read.csv('data/raw/Customer Churn.csv', check.names=FALSE)
original_names <- names(raw)
names(raw) <- c('call_failure','complains','subscription_length','charge_amount',
 'seconds_of_use','frequency_of_use','frequency_of_sms','distinct_called_numbers',
 'age_group','tariff_plan','status','age','customer_value','churn')
stopifnot(nrow(raw)==3150L, ncol(raw)==14L, !anyNA(raw),
 all(vapply(raw,function(x)all(is.finite(x)),logical(1))),
 all(raw$churn %in% 0:1), all(raw$complains %in% 0:1),
 all(raw$tariff_plan %in% 1:2), all(raw$status %in% 1:2),
 all(raw$age_group %in% 1:5), all(as.matrix(raw)>=0))
write.csv(data.frame(original_name=original_names,clean_name=names(raw)),
 'outputs/tables/column_names.csv',row.names=FALSE)
audit <- data.frame(variable=names(raw),missing=vapply(raw,function(x)sum(is.na(x)),integer(1)),
 unique_values=vapply(raw,function(x)length(unique(x)),integer(1)),
 minimum=vapply(raw,min,numeric(1)),maximum=vapply(raw,max,numeric(1)),
 zero_count=vapply(raw,function(x)sum(x==0),integer(1)))
write.csv(audit,'outputs/tables/raw_variable_audit.csv',row.names=FALSE)
write.csv(as.data.frame(table(age_group=raw$age_group,age=raw$age)),
 'outputs/tables/age_redundancy.csv',row.names=FALSE)
write.csv(as.data.frame(table(charge_code=raw$charge_amount)),
 'outputs/tables/charge_code_counts.csv',row.names=FALSE)
full_key <- do.call(paste,c(raw,sep='|'))
raw_xkey <- do.call(paste,c(raw[setdiff(names(raw),'churn')],sep='|'))
groups_raw <- split(seq_len(nrow(raw)),raw_xkey)
conflict <- vapply(groups_raw,function(i)length(unique(raw$churn[i]))>1,logical(1))
write.csv(data.frame(row_id=seq_len(nrow(raw)),duplicate_full_row=duplicated(full_key),
 raw_predictor_group=match(raw_xkey,unique(raw_xkey))),
 'outputs/tables/duplicate_record_map.csv',row.names=FALSE)
write.csv(data.frame(row_id=which(raw$charge_amount>9),
 charge_amount=raw$charge_amount[raw$charge_amount>9]),
 'outputs/tables/undocumented_charge_rows.csv',row.names=FALSE)
clean <- raw
clean$row_id <- seq_len(nrow(clean))
# Keep the raw charge code. Treat undocumented code 10 as missing.
# Estimate its replacement median within each training fold.
clean$charge_amount_raw <- clean$charge_amount
clean$charge_amount[clean$charge_amount>9] <- NA_real_
clean$complains <- factor(clean$complains,0:1,c('no','yes'))
clean$tariff_plan <- factor(clean$tariff_plan,1:2,c('pay_as_you_go','contractual'))
clean$status <- factor(clean$status,1:2,c('active','non_active'))
clean$age_group <- factor(clean$age_group,1:5,paste0('group_',1:5))
clean$age_band <- factor(ifelse(raw$age_group<=2,'groups_1_2',
 ifelse(raw$age_group==3,'group_3','groups_4_5')),
 levels=c('groups_1_2','group_3','groups_4_5'))
# Save the full-training age bands for reference.
# common.R fits pooling within each fold; the split uses original age groups.
clean$churn <- factor(clean$churn,0:1,c('no','yes'))
# Group by predictors shared by the main and sensitivity models.
# Keep matching profiles together, including rows with different outcomes.
group_vars <- c('call_failure','complains','subscription_length','seconds_of_use',
 'frequency_of_use','frequency_of_sms','distinct_called_numbers','age_group','tariff_plan')
key <- do.call(paste,c(clean[group_vars],sep='|'))
clean$profile_group <- match(key,unique(key))
# Assign whole groups while balancing class counts.
assign_groups <- function(group,y,proportions,seed){
 set.seed(seed)
 ids <- unique(group)
 counts <- t(vapply(ids,function(g)c(no=sum(y[group==g]=='no'),yes=sum(y[group==g]=='yes')),numeric(2)))
 order_g <- order(-rowSums(counts),runif(length(ids)))
 target <- outer(proportions,colSums(counts))
 current <- matrix(0,nrow=length(proportions),ncol=2)
 assignment <- integer(length(ids))
 for(j in order_g){
  objective <- sapply(seq_along(proportions),function(k){
   next_count <- current; next_count[k,] <- next_count[k,]+counts[j,]
   sum((next_count-target)^2 / pmax(target,1))
  })
  best <- which(objective<=min(objective)+1e-12)
  k <- best[sample.int(length(best),1)]
  assignment[j]<-k; current[k,]<-current[k,]+counts[j,]
 }
 assignment[match(group,ids)]
}
split <- assign_groups(clean$profile_group,clean$churn,c(.8,.2),40522026)
clean$split <- ifelse(split==1,'train','test')
train <- clean[clean$split=='train',]
test <- clean[clean$split=='test',]
stopifnot(length(intersect(train$profile_group,test$profile_group))==0)
train$fold <- assign_groups(train$profile_group,train$churn,rep(.2,5),40522027)
for(f in 1:5)stopifnot(length(intersect(train$profile_group[train$fold==f],
 train$profile_group[train$fold!=f]))==0)
clean$fold <- train$fold[match(clean$row_id,train$row_id)]
split_summary <- do.call(rbind,lapply(c('train','test'),function(s){
 z<-clean[clean$split==s,];data.frame(split=s,n=nrow(z),no=sum(z$churn=='no'),
 yes=sum(z$churn=='yes'),churn_rate=mean(z$churn=='yes'),groups=length(unique(z$profile_group)))
}))
write.csv(split_summary,'outputs/tables/split_summary.csv',row.names=FALSE)
write.csv(as.data.frame(table(fold=train$fold,churn=train$churn)),
 'outputs/tables/cv_fold_counts.csv',row.names=FALSE)
write.csv(clean,'data/processed/telecom_clean_all.csv',row.names=FALSE)
write.csv(train,'data/processed/train.csv',row.names=FALSE)
write.csv(test,'data/processed/test_locked.csv',row.names=FALSE)
saveRDS(list(train=train,test=test,clean=clean,raw=raw),'data/processed/split_data.rds')
summary <- data.frame(check=c('rows','raw_predictors','missing_cells','extra_identical_rows',
 'unique_raw_predictor_profiles','raw_profiles_with_conflicting_outcomes',
 'undocumented_charge_code_10','primary_grouping_profiles','rows_removed'),
 value=c(nrow(raw),ncol(raw)-1,sum(is.na(raw)),sum(duplicated(raw)),length(groups_raw),
 sum(conflict),sum(raw$charge_amount==10),length(unique(clean$profile_group)),0))
write.csv(summary,'outputs/tables/audit_summary.csv',row.names=FALSE)
print(summary); print(split_summary)
cat('\nTraining-only charge vs outcome:\n');print(table(train$charge_amount,train$churn))
cat('\nTraining-only correlation:\n')
print(round(cor(train[c('call_failure','subscription_length','charge_amount','seconds_of_use',
 'frequency_of_use','frequency_of_sms','distinct_called_numbers','customer_value')],use='pairwise.complete.obs'),2))
