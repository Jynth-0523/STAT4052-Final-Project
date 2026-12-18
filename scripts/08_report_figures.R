# Draw report figures from saved R results.
source('scripts/common.R')
suppressPackageStartupMessages(library(ggplot2))
dir.create('figures',showWarnings=FALSE)
readtab<-function(n)read.csv(file.path('outputs/tables',paste0(n,'.csv')),check.names=FALSE)
readimp<-function(n)read.csv(file.path('outputs/improvement/tables',paste0(n,'.csv')),check.names=FALSE)
label<-c(call_failure='Call failures',subscription_length='Subscription length',charge_amount='Charge code',
 seconds_of_use='Call duration',frequency_of_use='Call frequency',frequency_of_sms='SMS frequency',
 distinct_called_numbers='Distinct called numbers',complains='Complaint',age_band='Age band',tariff_plan='Tariff plan',status='Status')
theme_set(theme_minimal(base_size=11)+theme(panel.grid.minor=element_blank(),
 plot.title=element_text(size=12,face='bold'),axis.title=element_text(size=10),
 legend.position='bottom',panel.spacing=grid::unit(.25,'in'),plot.margin=margin(8,12,6,8)))
savefig<-function(name,p,w=7,h=3.2){
 ggsave(file.path('figures',paste0(name,'.png')),p,width=w,height=h,dpi=300,bg='white')
 ggsave(file.path('figures',paste0(name,'.pdf')),p,width=w,height=h,device=grDevices::pdf)
}
percent<-function(x)paste0(round(100*x),'%')
# Figure 1: training churn rates and counts.
z<-readtab('training_category_churn_rates');z<-z[z$variable %in% c('complains','status'),]
z$panel<-ifelse(z$variable=='complains','Complaint history','Service status')
z$group<-c('No complaint','Complaint','Active','Non-active')
z$display<-sprintf('%.1f%%\n%d / %d',100*z$churn_rate,z$churn,z$n)
p<-ggplot(z,aes(group,churn_rate))+geom_col(fill='#31688e',width=.55)+
 geom_text(aes(label=display),vjust=-.3,size=3.4,lineheight=1)+facet_wrap(~panel,scales='free_x')+
 scale_y_continuous(limits=c(0,1),labels=percent)+labs(x=NULL,y='Observed churn rate')
savefig('figure_01_training_patterns',p,7,2.6)
# Figure 2: KNN training/CV scores and forest tuning.
z<-readtab('cv_tuning_summary');z<-z[z$model!='Logistic regression',]
z$panel<-ifelse(z$model=='KNN','KNN: neighbors K','Random forest: variables m')
z$sample<-'Cross-validation'
columns<-c('model','parameter','mean_balanced_accuracy','sd_balanced_accuracy','panel','sample')
training<-readtab('knn_training_validation_summary');training<-training[training$sample=='Training',]
training$model<-'KNN';training$panel<-'KNN: neighbors K';training$sample<-'Training (KNN)'
z<-rbind(z[columns],training[columns])
z$sample<-factor(z$sample,levels=c('Cross-validation','Training (KNN)'))
p<-ggplot(z,aes(parameter,mean_balanced_accuracy,color=model,linetype=sample))+
 geom_line(linewidth=.65)+geom_point(size=1.8)+
 geom_errorbar(data=z[z$sample=='Cross-validation',],
  aes(ymin=mean_balanced_accuracy-sd_balanced_accuracy,ymax=mean_balanced_accuracy+sd_balanced_accuracy),width=.3)+
 facet_wrap(~panel,scales='free_x')+scale_color_manual(values=colors)+
 scale_linetype_manual(values=c('Cross-validation'='solid','Training (KNN)'='dashed'))+
 scale_y_continuous(labels=percent,limits=c(.6,1))+labs(x='Parameter value',y='Balanced accuracy',linetype=NULL)+
 guides(color='none',linetype=guide_legend(override.aes=list(color='grey30')))
savefig('figure_02_cv_tuning',p,7,2.9)
# Figure A2: test metrics with profile-bootstrap intervals.
z<-readtab('test_metric_group_bootstrap_intervals');z<-z[z$metric %in% c('balanced_accuracy','recall','precision'),]
z$metric<-factor(z$metric,levels=c('balanced_accuracy','recall','precision'),labels=c('Balanced accuracy','Churn recall','Precision'))
z$model<-factor(z$model,levels=rev(model_names))
p<-ggplot(z,aes(estimate,model,color=model))+geom_errorbar(aes(xmin=lower95,xmax=upper95),orientation='y',width=.18)+
 geom_point(size=2.5)+facet_wrap(~metric,nrow=1)+scale_color_manual(values=colors)+
 scale_x_continuous(limits=c(.2,1),labels=percent,breaks=c(.25,.5,.75,1))+
 labs(x='Estimate and 95% interval',y=NULL)+theme(legend.position='none',axis.text.y=element_text(size=9))
savefig('figure_A2_test_intervals',p,7,2.5)
# Figure 4: test ROC curves.
z<-readtab('test_roc_coordinates')
p<-ggplot(z,aes(false_positive_rate,true_positive_rate,color=model))+geom_abline(slope=1,intercept=0,linetype=2,color='grey65')+
 geom_path(linewidth=.75)+scale_color_manual(values=colors)+coord_equal()+
 scale_x_continuous(limits=c(0,1))+scale_y_continuous(limits=c(0,1))+
 labs(x='False-positive rate',y='True-positive rate',color=NULL)
savefig('figure_04_test_roc',p,5.8,3.4)
# Figure 6: forest Gini importance.
z<-readtab('random_forest_importance');z$variable<-label[z$variable]
p<-ggplot(z,aes(MeanDecreaseGini,reorder(variable,MeanDecreaseGini)))+
 geom_col(fill='#26846b',width=.65)+labs(x='Mean decrease in Gini impurity',y=NULL)
savefig('figure_06_rf_importance',p,7,3.2)
# Figure A1: forest OOB error by tree count.
z<-readtab('random_forest_oob_curve')
long<-do.call(rbind,lapply(setdiff(names(z),'trees'),function(v)data.frame(trees=z$trees,series=v,error=z[[v]])))
long$series<-factor(long$series,levels=c('OOB','no','yes'),labels=c('Overall','Non-churn','Churn'))
p<-ggplot(long,aes(trees,error,color=series))+geom_line(linewidth=.5)+
 labs(x='Number of trees',y='OOB classification error',color=NULL)+scale_y_continuous(labels=percent)
savefig('figure_A1_rf_oob',p,7,2.4)
write.csv(data.frame(figure=list.files('figures',pattern='png$')),'figures/index.csv',row.names=FALSE)

# Figure 3: confusion matrices with within-class percentages.
z<-readtab('test_confusion_matrices')
z$model<-factor(z$model,levels=model_names)
z$row_total<-ifelse(z$actual=='yes',99,531)
z$row_rate<-z$Freq/z$row_total
z$cell_label<-sprintf('%d\n(%.1f%%)',z$Freq,100*z$row_rate)
z$actual<-factor(z$actual,levels=c('no','yes'),labels=c('No churn','Churn'))
z$predicted<-factor(z$predicted,levels=c('no','yes'),labels=c('No churn','Churn'))
p<-ggplot(z,aes(predicted,actual,fill=row_rate))+geom_tile(color='white',linewidth=1)+
 geom_text(aes(label=cell_label,color=row_rate>.65),size=3.7,lineheight=1.05)+
 scale_color_manual(values=c('FALSE'='#202020','TRUE'='white'),guide='none')+
 scale_fill_gradient(low='#f1f5f9',high='#245779',limits=c(0,1),labels=percent)+
 facet_wrap(~model,nrow=1)+labs(x='Predicted class',y='Actual class',fill='Within actual class')+
 theme(panel.grid=element_blank(),strip.text=element_text(size=10),legend.position='bottom')
savefig('figure_03_confusion_matrices',p,7,2.7)
# Figure 5: logistic odds ratios on a log scale.
z<-readtab('logistic_odds_ratios_cluster_robust');z<-z[z$term!='(Intercept)',]
terms<-c(call_failure='Call failures (+1 SD)',subscription_length='Subscription (+1 SD)',charge_amount='Charge code (+1 SD)',
 seconds_of_use='Call duration (+1 SD)',frequency_of_use='Call frequency (+1 SD)',frequency_of_sms='SMS frequency (+1 SD)',
 distinct_called_numbers='Distinct numbers (+1 SD)',complainsyes='Complaint vs none',age_bandgroup_3='Age group 3 vs 1-2',
 age_bandgroups_4_5='Age groups 4-5 vs 1-2',tariff_plancontractual='Contractual vs pay-as-you-go',statusnon_active='Non-active vs active')
z$label<-factor(terms[z$term],levels=rev(unname(terms)))
p<-ggplot(z,aes(odds_ratio,label))+geom_vline(xintercept=1,linetype=2,color='grey50')+
 geom_errorbar(aes(xmin=cluster_low,xmax=cluster_high),orientation='y',width=.16,color='#31688e')+
 geom_point(color='#31688e',size=2)+scale_x_log10(breaks=c(.03,.1,.3,1,3,10,30,100),labels=c('0.03','0.1','0.3','1','3','10','30','100'))+
 labs(x='Conditional odds ratio (log scale), with 95% interval',y=NULL)+theme(panel.grid.minor=element_blank())
savefig('figure_05_logistic_odds_ratios',p,7,3.1)
# Figure B1: nested-CV scores for models and cutoffs.
z<-readimp('nested_cv_summary')
labels<-c('Baseline logistic: 0.5'='Original, cutoff 0.5','Selected logistic: 0.5'='Selected model, cutoff 0.5',
 'Baseline logistic: tuned threshold'='Original, tuned cutoff','Selected logistic: tuned threshold'='Selected model, tuned cutoff')
long<-do.call(rbind,lapply(c('accuracy','balanced_accuracy','recall'),function(m){
 data.frame(procedure=factor(labels[z$variant],levels=rev(unname(labels))),metric=m,value=z[[m]])
}))
long$metric<-factor(long$metric,levels=c('accuracy','balanced_accuracy','recall'),labels=c('Accuracy','Balanced accuracy','Churn recall'))
p<-ggplot(long,aes(value,procedure,color=metric))+
 geom_segment(aes(x=.4,xend=value,yend=procedure),color='grey80',linewidth=.7)+
 geom_point(size=2.5)+geom_text(aes(label=sprintf('%.1f',100*value)),hjust=-.25,size=3.2)+
 facet_wrap(~metric,nrow=1)+scale_color_manual(values=c('#31688e','#26846b','#d89224'))+
 scale_x_continuous(limits=c(.4,1.06),breaks=c(.5,.75,1),labels=percent)+
 labs(x='Outer-fold validation score',y=NULL)+theme(legend.position='none',panel.grid.major.y=element_blank(),
 axis.text.y=element_text(size=9),strip.text=element_text(size=10))
savefig('figure_07_nested_cv_tradeoff',p,7,2.5)
# Figure A3: learning curves with fixed settings.
z<-readtab('learning_curve_summary')
p<-ggplot(z,aes(training_rows,balanced_accuracy,color=model))+geom_line(linewidth=.8)+geom_point(size=2)+
 scale_color_manual(values=colors)+scale_y_continuous(labels=percent,limits=c(.65,.95))+
 labs(x='Average training rows per fit',y='Validation balanced accuracy',color=NULL)
savefig('figure_A3_learning_curves',p,7,2.6)
write.csv(data.frame(figure=list.files('figures',pattern='png$')),'figures/index.csv',row.names=FALSE)
