function tinyvgg_plots(out,report,history,d,split)
% Scientific training/result figures, saved with the model results.
  pkg load image; plots=fullfile(out,'plots'); if ~exist(plots,'dir'), mkdir(plots); end
  set(0,'defaultfigurevisible','off'); h=history.epoch;
  f=figure('position',[0 0 1200 500]);
  subplot(1,2,1); plot(h(:,1),h(:,2),'b-o','linewidth',1.4); hold on;
  plot([0;h(:,1)],[history.initial_validation(1);h(:,4)],'r-o','linewidth',1.4);
  xlabel('Epoch'); ylabel('Cross-entropy'); legend('Train (augmented minibatches)','Validation','location','northeast'); grid on;
  subplot(1,2,2); plot(h(:,1),100*h(:,3),'b-o','linewidth',1.4); hold on;
  plot([0;h(:,1)],100*[history.initial_validation(2);h(:,5)],'r-o','linewidth',1.4);
  xlabel('Epoch'); ylabel('Top-1 accuracy (%)'); legend('Train (augmented minibatches)','Validation','location','southeast'); grid on;
  print(f,fullfile(plots,'training_curves.png'),'-dpng','-r120'); close(f);
  labels=strrep(report.class_names,'_',' ');
  f=figure('position',[0 0 1450 1250]);
  ax=axes('position',[.22 .22 .72 .72]); imagesc(report.fp16.confusion); axis image; colorbar;
  set(ax,'xtick',1:45,'ytick',1:45,'xticklabel',labels,'yticklabel',labels,'fontsize',8);
  xtickangle(90); xlabel('Predicted class'); ylabel('True class');
  title(sprintf('FP16 weights: test confusion matrix, top-1 %.2f%%',100*report.fp16.accuracy));
  print(f,fullfile(plots,'fp16_confusion.png'),'-dpng','-r120'); close(f);
  f=figure('position',[0 0 1000 1400]); barh(1:45,100*report.fp16.per_class_recall); grid on;
  set(gca,'ytick',1:45,'yticklabel',labels,'ydir','reverse','fontsize',9); xlim([0 100]);
  xlabel('Recall (%)'); title('FP16 weights: per-class test accuracy');
  set(gca,'position',[.25 .06 .7 .9]);
  print(f,fullfile(plots,'per_class_accuracy.png'),'-dpng','-r120'); close(f);
  % Choose at most one example per class in each correct/error group.
  correct=find(report.fp16.predictions==report.fp16.truth); wrong=find(report.fp16.predictions~=report.fp16.truth);
  pick=[diverse(correct,report.fp16.truth,6),diverse(wrong,report.fp16.truth,6)];
  if isempty(pick), pick=1:min(12,numel(split.test)); end
  f=figure('position',[0 0 1300 950]);
  for j=1:numel(pick)
    k=pick(j); subplot(3,4,j); imshow(d.images(:,:,:,split.test(k)));
    confidence=report.fp16.probabilities(report.fp16.predictions(k),k);
    title({['True: ' labels{report.fp16.truth(k)}], ...
      sprintf('Pred: %s (%.0f%%)',labels{report.fp16.predictions(k)},100*confidence)},'fontsize',9,'interpreter','none');
  end
  print(f,fullfile(plots,'prediction_examples.png'),'-dpng','-r120'); close(f);
end
function pick=diverse(indices,truth,n)
  pick=[]; seen=[];
  for k=indices
    if ~ismember(truth(k),seen), pick(end+1)=k; seen(end+1)=truth(k); end
    if numel(pick)>=n, break; end
  end
end
