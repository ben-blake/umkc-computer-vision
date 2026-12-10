function cfg=tinyvgg_defaults(overrides)
  root=fileparts(fileparts(mfilename('fullpath')));
  cfg=struct('dataset','/home/lizhu/my.dataset/NWPU-RESISC45', ...
    'data_dir',fullfile(root,'data'),'run_name','tinyvgg32', ...
    'epochs',20,'batch_size',64,'eval_batch_size',128,'learning_rate',1e-3, ...
    'min_learning_rate',1e-4,'schedule_epochs',20,'weight_decay',1e-4, ...
    'clip_norm',5,'seed',7,'augment',true,'resume','', ...
    'train_per_class',500,'val_per_class',100,'test_per_class',100);
  if nargin
    keys=fieldnames(overrides);
    for k=1:numel(keys)
      assert(isfield(cfg,keys{k}),['Unknown option: ' keys{k}]); cfg.(keys{k})=overrides.(keys{k});
    end
  end
  assert(ischar(cfg.run_name)&&~isempty(regexp(cfg.run_name,'^[A-Za-z0-9_-]+$','once')),'Invalid run_name');
  for f={'epochs','batch_size','eval_batch_size','schedule_epochs','train_per_class','val_per_class','test_per_class'}
    v=cfg.(f{1}); assert(isscalar(v)&&isfinite(v)&&v>=1&&fix(v)==v,['Invalid ' f{1}]);
  end
  assert(cfg.train_per_class<=500&&cfg.val_per_class<=100&&cfg.test_per_class<=100,'Split limits exceeded');
  assert(cfg.learning_rate>0&&isfinite(cfg.learning_rate)&&cfg.min_learning_rate>0 ...
    &&cfg.min_learning_rate<=cfg.learning_rate,'Invalid learning rate');
  assert(cfg.weight_decay>=0&&isfinite(cfg.weight_decay)&&cfg.clip_norm>0&&isfinite(cfg.clip_norm),'Invalid regularization');
end
