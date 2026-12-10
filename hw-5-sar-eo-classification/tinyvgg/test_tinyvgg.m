function test_tinyvgg()
  rng(23,'twister'); net=tinyvgg_nn('init'); assert(tinyvgg_nn('count',net)==324685);
  % Double precision isolates analytic backpropagation from float32 cancellation.
  for field={'conv','fc'}
    f=field{1}; for k=1:numel(net.(f))
      net.(f){k}.W=double(net.(f){k}.W); net.(f){k}.b=double(net.(f){k}.b);
    end
  end
  x=randn(32,32,3,2); y=[1 45]; [z,c]=tinyvgg_nn('forward',net,x);
  assert(isequal(size(z),[45 2]) && isequal(c.feature_size,[4 4 64 2]));
  expected=[32 16 8];
  for k=1:3, assert(c.conv{k}.sz(1)==expected(k)); end
  [loss,g,stats,dx]=tinyvgg_nn('loss',net,x,y,1e-4); assert(isfinite(loss));
  eps=1e-6; worst=0;
  for field={'conv','fc'}
    f=field{1}; for k=1:numel(net.(f))
      for param={'W','b'}
        q=param{1}; grad=g.(f){k}.(q); [~,ix]=max(abs(grad(:)));
        a=net; b=net; a.(f){k}.(q)(ix)=a.(f){k}.(q)(ix)+eps; b.(f){k}.(q)(ix)=b.(f){k}.(q)(ix)-eps;
        numeric=(tinyvgg_nn('loss',a,x,y,1e-4)-tinyvgg_nn('loss',b,x,y,1e-4))/(2*eps);
        rel=abs(numeric-grad(ix))/max(1e-5,abs(numeric)+abs(grad(ix))); worst=max(worst,rel);
        assert(rel<2e-4,sprintf('Gradient failed %s %d %s: %g',f,k,q,rel));
      end
    end
  end
  [~,ix]=max(abs(dx(:))); a=x; b=x; a(ix)=a(ix)+eps; b(ix)=b(ix)-eps;
  numeric=(tinyvgg_nn('loss',net,a,y,1e-4)-tinyvgg_nn('loss',net,b,y,1e-4))/(2*eps);
  assert(abs(numeric-dx(ix))/max(1e-5,abs(numeric)+abs(dx(ix)))<2e-4);
  fprintf('Exact architecture, 324685 parameters, all 6 layer W/b gradients and input gradient passed (worst %.3g).\n',worst);
  % Cross-entropy must remain finite even with a 20,000-logit gap.
  extreme=net; extreme.fc{3}.W(:)=0; extreme.fc{3}.b(:)=-1e4; extreme.fc{3}.b(1)=1e4;
  l=tinyvgg_nn('loss',extreme,x,[45 45],0); assert(abs(l-20000)<1e-8);
  % Verify all finite half values round-trip bit-for-bit, including signed zero.
  h=uint16(0:65535); finite=bitand(h,uint16(31744))~=uint16(31744);
  assert(isequal(tinyvgg_fp16('encode',tinyvgg_fp16('decode',h(finite))),h(finite)));
  input=single([0 1 -2 65504 2^-14 2^-24 2^-25 1+2^-11 1+3*2^-11 Inf -Inf NaN]);
  encoded=tinyvgg_fp16('encode',input);
  assert(isequal(encoded(1:11),uint16([0 15360 49152 31743 1024 1 0 15360 15362 31744 64512])));
  assert(isnan(tinyvgg_fp16('decode',encoded(12))));
  fprintf('Stable softmax and exhaustive finite IEEE FP16 storage checks passed.\n');
  opt=[]; before=tinyvgg_nn('loss',net,x,y,0);
  for k=1:20
    [~,g]=tinyvgg_nn('loss',net,x,y,0); [net,opt]=tinyvgg_nn('update',net,g,opt,1e-3,5);
  end
  after=tinyvgg_nn('loss',net,x,y,0); assert(after<before/2,'Optimizer failed to fit a tiny batch');
  fprintf('Adam fixed-batch CE %.4f -> %.4f. All unit tests passed.\n',before,after);
end
