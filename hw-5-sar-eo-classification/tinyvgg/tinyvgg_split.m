function split=tinyvgg_split(d,cfg)
% Fixed ranges, never randomized. Subset limits are only for smoke tests.
  n=double(d.numbers);
  split.train=find(n>=1 & n<=cfg.train_per_class);
  split.val=find(n>=501 & n<=500+cfg.val_per_class);
  split.test=find(n>=601 & n<=600+cfg.test_per_class);
  assert(isempty(intersect(split.train,split.val)) && isempty(intersect(split.train,split.test)) ...
    &&isempty(intersect(split.val,split.test)),'Split overlap');
  for c=1:45
    assert(sum(d.labels(split.train)==c)==cfg.train_per_class);
    assert(sum(d.labels(split.val)==c)==cfg.val_per_class);
    assert(sum(d.labels(split.test)==c)==cfg.test_per_class);
  end
  split.fingerprint=hash('sha256',[d.fingerprint sprintf(':%d', ...
    [cfg.train_per_class cfg.val_per_class cfg.test_per_class])]);
end
