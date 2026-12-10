function x=tinyvgg_batch(images,normalization,augment)
% Normalize with training-only channel moments, with optional D4 augmentation.
  x=single(images)/255;
  if augment
    for k=1:size(x,4)
      im=x(:,:,:,k);
      if rand()<.5, im=im(:,end:-1:1,:); end
      im=rot90(im,randi(4)-1); x(:,:,:,k)=im;
    end
  end
  for c=1:3, x(:,:,c,:)= (x(:,:,c,:)-normalization.mean(c))/normalization.std(c); end
end
