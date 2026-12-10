function norm=tinyvgg_normalization(images,ids)
% Stable moments from training images only; no validation or test statistics.
  count=0; sums=zeros(1,3); squares=zeros(1,3);
  for start=1:512:numel(ids)
    pick=ids(start:min(start+511,numel(ids)));
    for c=1:3
      v=double(images(:,:,c,pick))/255; sums(c)=sums(c)+sum(v(:)); squares(c)=squares(c)+sum(v(:).^2);
    end
    count=count+32*32*numel(pick);
  end
  norm.mean=single(sums/count);
  norm.std=single(sqrt(max(squares/count-(sums/count).^2,1e-6)));
  norm.method='training-only RGB channel mean/std after antialiased 32x32 resize';
end
