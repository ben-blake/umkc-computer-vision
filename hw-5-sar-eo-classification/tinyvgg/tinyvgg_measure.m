function result=tinyvgg_measure(net,normalization,d,ids,batch_size)
% Stable softmax metrics. Confusion rows=true class, columns=predicted class.
  n=numel(ids); probabilities=zeros(45,n,'single'); loss=0;
  for start=1:batch_size:n
    dest=start:min(start+batch_size-1,n); pick=ids(dest);
    x=tinyvgg_batch(d.images(:,:,:,pick),normalization,false);
    z=double(tinyvgg_nn('forward',net,x)); z=bsxfun(@minus,z,max(z,[],1));
    logp=bsxfun(@minus,z,log(sum(exp(z),1)));
    y=double(d.labels(pick)); loss=loss-sum(logp(sub2ind(size(logp),y,1:numel(y))));
    probabilities(:,dest)=single(exp(logp));
  end
  [~,pred]=max(probabilities,[],1); y=double(d.labels(ids));
  [~,ranking]=sort(probabilities,1,'descend'); top5=any(bsxfun(@eq,ranking(1:5,:),y),1);
  confusion=accumarray([y(:),pred(:)],1,[45 45]);
  recall=diag(confusion)./max(sum(confusion,2),1);
  result=struct('cross_entropy',loss/n,'accuracy',mean(pred==y),'top5_accuracy',mean(top5), ...
    'confusion',confusion,'per_class_recall',recall,'macro_recall',mean(recall), ...
    'truth',y,'predictions',pred,'probabilities',probabilities,'indices',ids,'count',n);
end
