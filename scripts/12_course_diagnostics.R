# Add KNN training curves and odds ratios in original units.
# Keep the original folds, grid and models.
source('scripts/common.R')
train <- readRDS('data/processed/split_data.rds')$train
saved_cv <- read.csv('outputs/tables/cv_all_predictions.csv',check.names=FALSE)
saved_cv <- saved_cv[saved_cv$model=='KNN',]
k_grid <- sort(unique(saved_cv$parameter))
scores <- list(); training_predictions <- list(); j <- 0L
for(f in 1:5){
 a <- train[train$fold!=f,]; v <- train[train$fold==f,]
 stopifnot(!any(a$profile_group %in% v$profile_group))
 pp <- fit_preprocess(a)
 ax <- knn_matrix(apply_preprocess(a,pp,TRUE))
 vx <- knn_matrix(apply_preprocess(v,pp,TRUE))
 for(k in k_grid){
  # Training predictions include the point itself and all tied neighbors.
  pt <- knn_probability(ax,ax,a$churn,k,10000+f)
  pv <- knn_probability(ax,vx,a$churn,k,10000+f)
  previous <- saved_cv[saved_cv$fold==f & saved_cv$parameter==k,]
  previous <- previous[match(v$row_id,previous$row_id),]
  stopifnot(nrow(previous)==nrow(v),!anyNA(previous$row_id),
   identical(previous$row_id,v$row_id),max(abs(pv-previous$probability))<1e-12)
  j <- j+1L
  training_predictions[[j]] <- data.frame(fold=f,parameter=k,row_id=a$row_id,
   actual=a$churn,probability=pt)
  for(sample in c('Training','Validation')){
   y <- if(sample=='Training')a$churn else v$churn
   p <- if(sample=='Training')pt else pv
   scores[[length(scores)+1L]] <- data.frame(fold=f,parameter=k,sample=sample,
    n=length(y),as.list(metrics(y,p)),check.names=FALSE)
  }
 }
 cat('KNN training/validation comparison completed fold',f,'\n')
}
scores <- do.call(rbind,scores)
summary <- do.call(rbind,lapply(split(scores,list(scores$parameter,scores$sample),drop=TRUE),function(z){
 data.frame(parameter=z$parameter[1],sample=z$sample[1],folds=nrow(z),
  mean_accuracy=mean(z$accuracy),mean_balanced_accuracy=mean(z$balanced_accuracy),
  sd_balanced_accuracy=sd(z$balanced_accuracy),mean_recall=mean(z$recall))
}))
summary <- summary[order(summary$parameter,summary$sample),]
write_table(do.call(rbind,training_predictions),'knn_training_predictions')
write_table(scores,'knn_training_validation_fold_metrics')
write_table(summary,'knn_training_validation_summary')
stopifnot(nrow(scores)==5L*length(k_grid)*2L,all(summary$folds==5L))
original <- read.csv('outputs/tables/cv_tuning_summary.csv')
original <- original[original$model=='KNN',]
check <- summary[summary$sample=='Validation',]
original <- original[match(check$parameter,original$parameter),]
stopifnot(max(abs(check$mean_balanced_accuracy-original$mean_balanced_accuracy))<1e-12)

# Convert the coefficient and interval to five additional failed calls.
bundle <- readRDS('outputs/models/frozen_training_bundle.rds')
or <- read.csv('outputs/tables/logistic_odds_ratios_cluster_robust.csv')
or <- or[or$term=='call_failure',]
sig <- unname(bundle$fit$preprocess$sd['call_failure'])
stopifnot(nrow(or)==1L,sig>0,
 abs(unname(coef(bundle$fit$glm)['call_failure'])-or$coefficient)<1e-12)
delta <- 5/sig
contrast <- data.frame(predictor='call_failure',unit_change=5,training_sd=sig,
 log_odds_change=delta*or$coefficient,standard_error=delta*or$cluster_standard_error)
contrast$odds_ratio <- exp(contrast$log_odds_change)
contrast$lower95 <- exp(contrast$log_odds_change-qnorm(.975)*contrast$standard_error)
contrast$upper95 <- exp(contrast$log_odds_change+qnorm(.975)*contrast$standard_error)
write_table(contrast,'logistic_original_unit_contrasts')
cat('PASS: all 55 KNN validation fits reproduce the original probabilities; +5-call contrast saved.\n')
print(summary[summary$parameter %in% c(1,3,61),])
print(contrast)
