function report=evaluate_tinyvgg(fp32_path,fp16_path,d,history)
% Evaluate the validation-selected model. Test data never chooses a checkpoint.
  model=tinyvgg_load_model(fp32_path); cfg=model.cfg;
  if nargin<2 || isempty(fp16_path)
    fp16_path=fullfile(cfg.data_dir,[cfg.run_name '_best_fp16.mat']);
    tinyvgg_export_fp16(fp32_path,fp16_path);
  end
  if nargin<3, d=tinyvgg_data(cfg); end
  if nargin<4
    saved=load(fullfile(cfg.data_dir,[cfg.run_name '_latest.mat']),'state'); history=saved.state.history;
  end
  split=tinyvgg_split(d,cfg); assert(strcmp(split.fingerprint,model.split_fingerprint),'Dataset/split differs from trained model');
  half=tinyvgg_load_model(fp16_path);
  assert(half.epoch==model.epoch && strcmp(half.split_fingerprint,model.split_fingerprint),'FP16 model does not match FP32 checkpoint');
  fprintf('Testing best epoch %d on %d held-out images (FP32 and FP16 weights).\n',model.epoch,numel(split.test)); fflush(stdout);
  fp32=tinyvgg_measure(model.net,model.normalization,d,split.test,cfg.eval_batch_size);
  fp16=tinyvgg_measure(half.net,half.normalization,d,split.test,cfg.eval_batch_size);
  report=struct('fp32',fp32,'fp16',fp16,'fp32_path',fp32_path,'fp16_path',fp16_path, ...
    'best_epoch',model.epoch,'validation_accuracy',model.validation_accuracy, ...
    'class_names',{model.class_names},'test_paths',{d.paths(split.test)}, ...
    'top1_agreement',mean(fp32.predictions==fp16.predictions), ...
    'fp16_accuracy_delta_pp',100*(fp16.accuracy-fp32.accuracy), ...
    'max_probability_difference',max(abs(double(fp32.probabilities(:))-double(fp16.probabilities(:)))), ...
    'parameters',324685,'macs_per_image',1001088,'kmacs_per_input_pixel',.977625, ...
    'fp16_weight_bytes',649370,'fp32_weight_bytes',1298740, ...
    'training_precision','fp32','inference_arithmetic','fp32 CPU, decoding FP16 storage first');
  out=fullfile(cfg.data_dir,[cfg.run_name '_results']); if ~exist(out,'dir'), mkdir(out); end
  tinyvgg_save(fullfile(out,'metrics.mat'),'report',report);
  tinyvgg_save(fullfile(out,'history.mat'),'history',history);
  write_tables(out,report,d,split);
  tinyvgg_plots(out,report,history,d,split);
  fid=fopen(fullfile(out,'summary.txt'),'w'); assert(fid>=0);
  fprintf(fid,'TinyVGG NWPU-RESISC45: fixed numeric filename split\n');
  fprintf(fid,'Train 001-%03d / validation 501-%03d / test 601-%03d in each of 45 classes\n', ...
    cfg.train_per_class,500+cfg.val_per_class,600+cfg.test_per_class);
  fprintf(fid,'Training: FP32; inference: FP32 arithmetic with FP32 or decoded FP16 weights.\n');
  fprintf(fid,'Best epoch: %d; validation top-1 %.4f%%\n',model.epoch,100*model.validation_accuracy);
  fprintf(fid,'Test images: %d\nFP32 top-1: %.4f%%\nFP16 top-1: %.4f%%\n',fp32.count,100*fp32.accuracy,100*fp16.accuracy);
  fprintf(fid,'FP32 top-5: %.4f%%\nFP16 top-5: %.4f%%\n',100*fp32.top5_accuracy,100*fp16.top5_accuracy);
  fprintf(fid,'FP32 mean per-class recall: %.4f%%\nFP16 mean per-class recall: %.4f%%\n',100*fp32.macro_recall,100*fp16.macro_recall);
  fprintf(fid,'FP16 minus FP32 top-1: %+.6f percentage points\nTop-1 prediction agreement: %.6f%%\n', ...
    report.fp16_accuracy_delta_pp,100*report.top1_agreement);
  fprintf(fid,'FP32 CE: %.8f\nFP16 CE: %.8f\n',fp32.cross_entropy,fp16.cross_entropy);
  fprintf(fid,'Max posterior difference: %.8g\n',report.max_probability_difference);
  fprintf(fid,'Learned parameters: 324685\nMACs/image: 1001088\nkMACs/32x32 input pixel: 0.977625\n');
  fprintf(fid,'Raw FP32 weight bytes: 1298740\nRaw FP16 weight bytes: 649370\n');
  fprintf(fid,'Dataset fingerprint: %s\n',model.dataset_fingerprint);
  fprintf(fid,'Grayscale images replicated into RGB: %d\n',numel(d.grayscale_paths)); fclose(fid);
  fprintf('Test FP32: %.2f%% top-1, %.2f%% top-5 | FP16: %.2f%% top-1, %.2f%% top-5\n', ...
    100*fp32.accuracy,100*fp32.top5_accuracy,100*fp16.accuracy,100*fp16.top5_accuracy);
  fprintf('Results: %s\n',out); fflush(stdout);
end
function write_tables(out,r,d,split)
  fid=fopen(fullfile(out,'per_class.csv'),'w'); assert(fid>=0);
  fprintf(fid,'class_index,class_name,test_count,fp32_correct,fp16_correct,fp32_recall,fp16_recall\n');
  for c=1:45
    fprintf(fid,'%d,%s,%d,%d,%d,%.8f,%.8f\n',c,r.class_names{c},sum(r.fp32.confusion(c,:)), ...
      r.fp32.confusion(c,c),r.fp16.confusion(c,c),r.fp32.per_class_recall(c),r.fp16.per_class_recall(c));
  end
  fclose(fid);
  fid=fopen(fullfile(out,'predictions.csv'),'w'); assert(fid>=0);
  fprintf(fid,'path,true_class,fp32_prediction,fp32_confidence,fp16_prediction,fp16_confidence\n');
  for k=1:numel(split.test)
    p32=r.fp32.predictions(k); p16=r.fp16.predictions(k);
    fprintf(fid,'"%s",%s,%s,%.8f,%s,%.8f\n',strrep(d.paths{split.test(k)},'"','""'), ...
      r.class_names{r.fp32.truth(k)},r.class_names{p32},r.fp32.probabilities(p32,k), ...
      r.class_names{p16},r.fp16.probabilities(p16,k));
  end
  fclose(fid);
  for field={'fp32','fp16'}
    name=field{1}; fid=fopen(fullfile(out,[name '_confusion.csv']),'w'); assert(fid>=0);
    fprintf(fid,'true_class'); for c=1:45, fprintf(fid,',%s',r.class_names{c}); end; fprintf(fid,'\n');
    for c=1:45
      fprintf(fid,'%s',r.class_names{c}); fprintf(fid,',%d',r.(name).confusion(c,:)); fprintf(fid,'\n');
    end
    fclose(fid);
  end
end
