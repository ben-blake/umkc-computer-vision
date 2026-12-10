function [label, probabilities, top5]=demo_tinyvgg_predict(image_path)
% Prediction example with the validation-selected exported FP16 model.
  root=fileparts(fileparts(mfilename('fullpath')));
  if nargin<1
    image_path='/home/lizhu/my.dataset/NWPU-RESISC45/airplane/airplane_601.jpg';
  end
  model_path=fullfile(root,'data','tinyvgg32_best_fp16.mat');
  [label,probabilities,top5]=predict_tinyvgg(model_path,image_path);
  fprintf('Prediction: %s\n',label);
  for k=1:5
    fprintf('%-24s %.4f\n',top5.class_names{k},top5.probabilities(k));
  end
end
