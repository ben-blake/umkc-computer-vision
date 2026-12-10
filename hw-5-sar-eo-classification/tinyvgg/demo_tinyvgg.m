function [model,history,report]=demo_tinyvgg(mode)
% Full uses all 31,500 images with the fixed user-specified split.
  if nargin<1, mode='full'; end
  switch mode
    case 'full', cfg=struct();
    case 'smoke'
      cfg=struct('run_name','smoke32','epochs',2,'train_per_class',4, ...
        'val_per_class',2,'test_per_class',2,'batch_size',16);
    otherwise, error('Use full or smoke');
  end
  [model,history,report]=train_tinyvgg(cfg);
end
