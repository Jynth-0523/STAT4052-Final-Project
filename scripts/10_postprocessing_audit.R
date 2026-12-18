# Check matching inputs after age pooling and imputation.
# This later sensitivity check uses the original predictions.
source('scripts/common.R')
d <- readRDS('data/processed/split_data.rds')
bundle <- readRDS('outputs/models/frozen_training_bundle.rds')
row_key <- function(x) {
 parts <- lapply(x, function(v) if(is.numeric(v)) sprintf('%.17g',v) else as.character(v))
 do.call(paste,c(parts,sep='|'))
}
input_overlap <- function(a,v,vars) {
 pp <- fit_preprocess(a,vars)
 ka <- row_key(apply_preprocess(a,pp,FALSE))
 kv <- row_key(apply_preprocess(v,pp,FALSE))
 list(training_keys=ka,validation_keys=kv,overlap=kv %in% ka)
}
summary <- list(); details <- list(); counter <- 0L
for(scenario in c('primary','without_status')) {
 vars <- if(scenario=='primary') predictor_vars else setdiff(predictor_vars,'status')
 # Check the original test split for the primary models.
 partitions <- if(scenario=='primary') c(0L,1:5) else 1:5
 for(f in partitions) {
  a <- if(f==0L) d$train else d$train[d$train$fold!=f,]
  v <- if(f==0L) d$test else d$train[d$train$fold==f,]
  z <- input_overlap(a,v,vars)
  counter <- counter+1L
  summary[[counter]] <- data.frame(scenario=scenario,partition=if(f==0L)'test' else paste0('cv_fold_',f),
   validation_rows=nrow(v),overlapping_rows=sum(z$overlap),
   overlapping_profiles=length(unique(z$validation_keys[z$overlap])))
  if(any(z$overlap)) {
   details[[length(details)+1L]] <- data.frame(scenario=scenario,
    partition=if(f==0L)'test' else paste0('cv_fold_',f),row_id=v$row_id[z$overlap],
    actual=v$churn[z$overlap],training_row_ids=vapply(z$validation_keys[z$overlap],
     function(key)paste(a$row_id[z$training_keys==key],collapse=';'),character(1)))
  }
 }
}
write_table(do.call(rbind,summary),'postprocessing_overlap_summary')
write_table(do.call(rbind,details),'postprocessing_overlap_rows')
# Keep the original models, predictions, cutoffs and split.
pred <- read.csv('outputs/tables/test_predictions.csv',check.names=FALSE)
stopifnot(identical(pred$row_id,d$test$row_id))
overlap <- input_overlap(d$train,d$test,predictor_vars)$overlap
m <- list();j<-0L
for(subset in c('original_test','excluding_exact_input_overlap')) {
 keep <- if(subset=='original_test') rep(TRUE,nrow(pred)) else !overlap
 for(model in model_names) {
  j<-j+1L
  m[[j]]<-data.frame(subset=subset,model=model,n=sum(keep),churners=sum(pred$actual[keep]=='yes'),
   as.list(metrics(pred$actual[keep],pred[[model]][keep])))
 }
}
write_table(do.call(rbind,m),'postprocessing_overlap_test_sensitivity')
# Remove matching validation rows from the without-status comparison.
# Use the original settings and CV predictions; do not retune.
cv <- bundle$cv_no_status
if(is.null(cv$predictions)) {
 # Recreate missing without-status predictions with the original settings and seeds.
 preds <- list(); j <- 0L
 for(f in 1:5) {
  a <- d$train[d$train$fold!=f,];v <- d$train[d$train$fold==f,]
  pp <- fit_preprocess(a,setdiff(predictor_vars,'status'))
  ax <- apply_preprocess(a,pp,TRUE);vx <- apply_preprocess(v,pp,TRUE)
  au <- apply_preprocess(a,pp,FALSE);vu <- apply_preprocess(v,pp,FALSE)
  for(model in model_names) {
   parameter <- cv$best$parameter[cv$best$model==model]
   if(model=='Logistic regression') {
    g <- glm(y~.,data=data.frame(y=as.integer(a$churn=='yes'),ax),family=binomial(),
     control=glm.control(maxit=100))
    probability <- as.numeric(predict(g,vx,type='response'))
   } else if(model=='KNN') {
    probability <- knn_probability(knn_matrix(ax),knn_matrix(vx),a$churn,parameter,10000+f)
   } else {
    set.seed(20000+f)
    forest <- randomForest(x=au,y=a$churn,ntree=1000,mtry=parameter)
    probability <- as.numeric(predict(forest,vu,type='prob')[,'yes'])
   }
   expected <- cv$scores[cv$scores$fold==f & cv$scores$model==model & cv$scores$parameter==parameter,]
   observed <- metrics(v$churn,probability)
   stopifnot(nrow(expected)==1L,all(abs(observed-as.numeric(expected[1,names(observed)]))<1e-10))
   j<-j+1L
   preds[[j]] <- data.frame(fold=f,row_id=v$row_id,model=model,parameter=parameter,y=v$churn,probability=probability)
  }
 }
 cv$predictions <- do.call(rbind,preds)
}
write_table(cv$predictions[cv$predictions$parameter==cv$best$parameter[match(cv$predictions$model,cv$best$model)],],
 'without_status_selected_predictions')
fold_scores <- list(); idx <- 0L
for(f in 1:5) {
 a <- d$train[d$train$fold!=f,];v <- d$train[d$train$fold==f,]
 overlap_ids <- v$row_id[input_overlap(a,v,setdiff(predictor_vars,'status'))$overlap]
 for(model in model_names) {
  setting <- cv$best$parameter[cv$best$model==model]
  z <- cv$predictions[cv$predictions$fold==f & cv$predictions$model==model &
   cv$predictions$parameter==setting,]
  for(subset in c('original_cv','excluding_exact_input_overlap')) {
   keep <- if(subset=='original_cv')rep(TRUE,nrow(z))else !z$row_id %in% overlap_ids
   idx <- idx+1L
   fold_scores[[idx]] <- data.frame(subset=subset,model=model,fold=f,n=sum(keep),
    as.list(metrics(z$y[keep],z$probability[keep])))
  }
 }
}
fold_scores <- do.call(rbind,fold_scores)
write_table(fold_scores,'without_status_overlap_cv_fold_metrics')
cv_summary <- do.call(rbind,lapply(split(fold_scores,paste(fold_scores$subset,fold_scores$model)),function(z){
 data.frame(subset=z$subset[1],model=z$model[1],n=sum(z$n),
  mean_balanced_accuracy=mean(z$balanced_accuracy),mean_accuracy=mean(z$accuracy),mean_recall=mean(z$recall))
}))
write_table(cv_summary,'without_status_overlap_cv_summary')
print(cv_summary)

# Save the usage correlation for interpreting the coefficients.
correlation <- cor(d$train$seconds_of_use,d$train$frequency_of_use)
write_table(data.frame(variable_1='seconds_of_use',variable_2='frequency_of_use',
 n=nrow(d$train),correlation=correlation),'duration_frequency_correlation')
writeLines(c('Post-hoc audit: age pooling can merge original predictor profiles.',
 'The original split, fitted models, cutoffs and primary test metrics are unchanged.',
 'Subset results use the original saved predictions; this is not a fresh independent test.',
 'The revised pipeline learns the sparse-age pooling map within every fitting partition.',
 'This revision follows the original evaluation; it does not create a new untouched test sample.'),
 'outputs/postprocessing_audit_notes.txt')
print(do.call(rbind,summary))
print(do.call(rbind,m)[,c('subset','model','n','balanced_accuracy','recall')])
