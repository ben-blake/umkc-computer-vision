function [model,history,report]=train_tinyvgg(overrides)
% FP32 training with the exact requested architecture and fixed filename split.
  if nargin<1, overrides=struct(); end
  saved=[];
  if isfield(overrides,'resume') && ~isempty(overrides.resume)
    s=load(overrides.resume,'state'); assert(isfield(s,'state'),'Use a _latest.mat training checkpoint');
    saved=s.state; assert(saved.net.version==2,'Old 64x64 checkpoints cannot resume the new 32x32 architecture'); base=saved.cfg; keys=fieldnames(overrides);
    for k=1:numel(keys), base.(keys{k})=overrides.(keys{k}); end
    cfg=tinyvgg_defaults(base);
    locked={'dataset','data_dir','run_name','train_per_class','val_per_class','test_per_class', ...
      'batch_size','seed','augment','learning_rate','min_learning_rate','schedule_epochs','weight_decay','clip_norm'};
    for k=1:numel(locked)
      assert(isequal(cfg.(locked{k}),saved.cfg.(locked{k})),['Resume setting changed: ' locked{k}]);
    end
  else, cfg=tinyvgg_defaults(overrides); end
  if ~exist(cfg.data_dir,'dir'), mkdir(cfg.data_dir); end
  results_dir=fullfile(cfg.data_dir,[cfg.run_name '_results']);
  if ~exist(results_dir,'dir'), mkdir(results_dir); end
  d=tinyvgg_data(cfg); split=tinyvgg_split(d,cfg); tinyvgg_manifest(d,split,results_dir);
  rng(cfg.seed,'twister');
  if isempty(saved)
    normalization=tinyvgg_normalization(d.images,split.train); net=tinyvgg_nn('init');
    opt=[]; first=0; best_accuracy=-Inf; best_ce=Inf; best_epoch=0;
    history.epoch=zeros(0,8);
    baseline=tinyvgg_measure(net,normalization,d,split.val,cfg.eval_batch_size);
    history.initial_validation=[baseline.cross_entropy,baseline.accuracy];
    fprintf('Initial validation CE %.4f, top-1 %.2f%%\n',baseline.cross_entropy,100*baseline.accuracy);
  else
    assert(strcmp(saved.split_fingerprint,split.fingerprint),'Dataset or split changed since checkpoint');
    net=saved.net; normalization=saved.normalization; opt=saved.opt; first=saved.epoch;
    history=saved.history; best_accuracy=saved.best_accuracy; best_ce=saved.best_ce; best_epoch=saved.best_epoch;
    rng(saved.rng_state);
  end
  best_path=fullfile(cfg.data_dir,[cfg.run_name '_best_fp32.mat']);
  latest_path=fullfile(cfg.data_dir,[cfg.run_name '_latest.mat']);
  if ~isempty(saved), assert(exist(best_path,'file')==2,'Original best checkpoint must remain available'); end
  fprintf('Training FP32 TinyVGG: %d parameters; train/val/test = %d/%d/%d\n', ...
    tinyvgg_nn('count',net),numel(split.train),numel(split.val),numel(split.test)); fflush(stdout);
  timer=tic();
  for epoch=first+(1:cfg.epochs)
    progress=min((epoch-1)/max(1,cfg.schedule_epochs-1),1);
    lr=cfg.min_learning_rate+.5*(cfg.learning_rate-cfg.min_learning_rate)*(1+cos(pi*progress));
    order=split.train(randperm(numel(split.train))); ce_sum=0; objective_sum=0; correct=0; seen=0;
    for start=1:cfg.batch_size:numel(order)
      ids=order(start:min(start+cfg.batch_size-1,numel(order))); y=d.labels(ids);
      x=tinyvgg_batch(d.images(:,:,:,ids),normalization,cfg.augment);
      [loss,g,stats]=tinyvgg_nn('loss',net,x,y,cfg.weight_decay);
      assert(isfinite(loss),'Non-finite loss: reduce learning rate');
      [net,opt]=tinyvgg_nn('update',net,g,opt,lr,cfg.clip_norm);
      n=numel(ids); ce_sum=ce_sum+n*stats.cross_entropy; objective_sum=objective_sum+n*loss;
      correct=correct+n*stats.accuracy; seen=seen+n;
    end
    val=tinyvgg_measure(net,normalization,d,split.val,cfg.eval_batch_size);
    history.epoch(end+1,:)=[epoch,ce_sum/seen,correct/seen,val.cross_entropy,val.accuracy,lr,objective_sum/seen,toc(timer)];
    improved=val.accuracy>best_accuracy || (val.accuracy==best_accuracy && val.cross_entropy<best_ce);
    if improved
      best_accuracy=val.accuracy; best_ce=val.cross_entropy; best_epoch=epoch;
      model=struct('net',net,'normalization',normalization,'class_names',{d.class_names}, ...
        'cfg',cfg,'storage','fp32','training_precision','fp32','epoch',epoch, ...
        'validation_accuracy',best_accuracy,'validation_cross_entropy',best_ce, ...
        'split_fingerprint',split.fingerprint,'dataset_fingerprint',d.fingerprint);
      tinyvgg_save(best_path,'model',model);
    end
    state=struct('net',net,'normalization',normalization,'opt',opt,'cfg',cfg,'epoch',epoch, ...
      'history',history,'best_accuracy',best_accuracy,'best_ce',best_ce,'best_epoch',best_epoch, ...
      'split_fingerprint',split.fingerprint,'rng_state',rng());
    tinyvgg_save(latest_path,'state',state);
    fprintf('epoch %2d | CE %.4f / %.4f | accuracy %.2f%% / %.2f%% | lr %.3g | %.1fs%s\n', ...
      epoch,ce_sum/seen,val.cross_entropy,100*correct/seen,100*val.accuracy,lr,toc(timer), ...
      ternary(improved,' [best]','')); fflush(stdout);
  end
  half_path=fullfile(cfg.data_dir,[cfg.run_name '_best_fp16.mat']);
  export=tinyvgg_export_fp16(best_path,half_path);
  fprintf('FP16 weights: %d bytes; max weight error %.6g\n',export.weight_bytes,export.max_abs_weight_error);
  report=evaluate_tinyvgg(best_path,half_path,d,history);
  model=tinyvgg_load_model(half_path);
end
function v=ternary(test,a,b), if test, v=a; else, v=b; end; end
