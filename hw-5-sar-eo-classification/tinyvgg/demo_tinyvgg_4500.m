function sample=demo_tinyvgg_4500()
% Full held-out test split: 100 images in each of 45 classes.
% Reuses saved per-image predictions from the validation-selected checkpoint.
  pkg load image;
  root=fileparts(fileparts(mfilename('fullpath'))); out=fullfile(root,'ppt');
  if ~exist(out,'dir'), mkdir(out); end
  src=load(fullfile(root,'data','tinyvgg32_results','metrics.mat'),'report'); r=src.report;
  assert(r.fp16.count==4500,'Expected all 4500 test images');
  ids=1:r.fp16.count; truth=r.fp16.truth(ids); pred=r.fp16.predictions(ids);
  C=accumarray([truth(:),pred(:)],1,[45 45]);
  sample=struct('indices',ids,'paths',{r.test_paths(ids)},'truth',truth, ...
    'predictions',pred,'confusion',C,'class_names',{r.class_names}, ...
    'fp16_accuracy',mean(truth==pred),'fp32_accuracy',mean(truth==r.fp32.predictions(ids)), ...
    'counts_per_class',sum(C,2),'model_path',r.fp16_path);
  assert(sum(C(:))==4500 && numel(unique(ids))==4500 && all(sum(C,2)==100));
  fid=fopen(fullfile(out,'test4500_manifest.csv'),'w');
  fprintf(fid,'test_index,path,true_class,predicted_class\n');
  for k=1:4500
    fprintf(fid,'%d,"%s",%s,%s\n',ids(k),strrep(sample.paths{k},'"','""'),r.class_names{truth(k)},r.class_names{pred(k)});
  end
  fclose(fid); dlmwrite(fullfile(out,'test4500_confusion_counts.csv'),C,',');
  tinyvgg_save(fullfile(out,'test4500_metrics.mat'),'sample',sample);
  fid=fopen(fullfile(out,'test4500_metrics.json'),'w'); fprintf(fid,'%s',jsonencode(sample)); fclose(fid);
  % pngcairo preserves rotated 45-class labels consistently under gnuplot.
  dat=fullfile(out,'test4500_confusion_grid.dat'); fid=fopen(dat,'w');
  for row=1:45
    for col=1:45, fprintf(fid,'%d %d %d\n',col,row,C(row,col)); end
    fprintf(fid,'\n');
  end
  fclose(fid); gp=fullfile(out,'test4500_confusion.gp'); fid=fopen(gp,'w');
  fprintf(fid,'set terminal pngcairo size 2400,2400 font "Arial,18" noenhanced\n');
  fprintf(fid,'set output "%s"\n',fullfile(out,'test4500_confusion.png'));
  fprintf(fid,'set lmargin at screen 0.22\nset rmargin at screen 0.89\nset bmargin at screen 0.23\nset tmargin at screen 0.90\n');
  fprintf(fid,'set xrange [0.5:45.5]\nset yrange [45.5:0.5]\nset cbrange [0:%d]\n',max(C(:)));
  fprintf(fid,'set palette defined (0 "#ffffff", 1 "#2020ff")\nset key off\n');
  for ax={'x','y'}
    fprintf(fid,'set %stics (',ax{1});
    for c=1:45
      if c>1, fprintf(fid,', '); end
      fprintf(fid,'"%s" %d',strrep(r.class_names{c},'_',' '),c);
    end
    fprintf(fid,')\n');
  end
  fprintf(fid,'set xtics rotate by 60 right\nset xlabel "Predicted class" offset 0,-8\nset ylabel "True class" offset -20,0\n');
  fprintf(fid,'set title "Full test: 45 classes x 100 images, FP16 weights: %.2f%% accuracy"\n',100*sample.fp16_accuracy);
  fprintf(fid,'plot "%s" using 1:2:3 with image\n',dat); fclose(fid);
  [status,msg]=system(sprintf('gnuplot "%s"',gp)); assert(status==0,msg);
  h=load(fullfile(root,'data','tinyvgg32_results','history.mat'),'history');
  evidence=struct('history',h.history,'full_fp32_accuracy',r.fp32.accuracy, ...
    'full_fp16_accuracy',r.fp16.accuracy,'top5',r.fp16.top5_accuracy, ...
    'best_epoch',r.best_epoch,'validation_accuracy',r.validation_accuracy, ...
    'agreement',r.top1_agreement,'sample',sample);
  fid=fopen(fullfile(out,'deck_fulltest_evidence.json'),'w'); fprintf(fid,'%s',jsonencode(evidence)); fclose(fid);
  fprintf('Full test: %d correct / 4500, %.4f%% accuracy, class counts %d..%d\n',trace(C),100*sample.fp16_accuracy,min(sum(C,2)),max(sum(C,2)));
end
