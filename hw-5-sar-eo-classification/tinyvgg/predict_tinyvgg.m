function [label,probabilities,top5]=predict_tinyvgg(model_path,image)
% Image path or uint8 RGB image, with the same resize/normalization as training.
  pkg load image; model=tinyvgg_load_model(model_path);
  if ischar(image), image=imread(image); end
  if ndims(image)==2, image=repmat(image,[1 1 3]); end
  assert(isa(image,'uint8') && ndims(image)==3 && size(image,3)==3,'Expected uint8 RGB image');
  if size(image,1)~=32 || size(image,2)~=32
    image=imresize(image,[32 32],'bicubic','Antialiasing',true);
  end
  x=tinyvgg_batch(image,model.normalization,false);
  z=double(tinyvgg_nn('forward',model.net,x)); z=z-max(z);
  probabilities=exp(z)/sum(exp(z)); [scores,order]=sort(probabilities,'descend');
  label=model.class_names{order(1)};
  top5=struct('class_names',{model.class_names(order(1:5))},'probabilities',scores(1:5));
  if nargout==0
    for k=1:5, fprintf('%-24s %.4f\n',top5.class_names{k},top5.probabilities(k)); end
  end
end
