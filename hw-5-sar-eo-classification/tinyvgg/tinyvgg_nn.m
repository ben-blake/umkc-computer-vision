function varargout=tinyvgg_nn(action,varargin)
% Exact requested TinyVGG architecture with analytic Octave backpropagation.
  switch action
    case 'init', varargout{1}=init();
    case 'forward', [varargout{1:nargout}]=forward(varargin{:});
    case 'loss', [varargout{1:nargout}]=loss_grad(varargin{:});
    case 'update', [varargout{1:nargout}]=update(varargin{:});
    case 'count', varargout{1}=count(varargin{1});
    otherwise, error('Unknown network action: %s',action);
  end
end
function net=init()
  widths=[3 16 32 64]; net.conv=cell(1,3); net.fc=cell(1,3);
  for k=1:3
    net.conv{k}.W=single(randn(widths(k+1),9*widths(k))*sqrt(2/(9*widths(k))));
    net.conv{k}.b=zeros(widths(k+1),1,'single');
  end
  widths=[4*4*64 256 128 45];
  for k=1:3
    gain=2; if k==3, gain=1; end
    net.fc{k}.W=single(randn(widths(k+1),widths(k))*sqrt(gain/widths(k)));
    net.fc{k}.b=zeros(widths(k+1),1,'single');
  end
  net.version=2; net.architecture='32x32x3-C16s2-C32s2-C64s2-F256-F128-F45';
end
function [logits,c]=forward(net,x)
  assert(size(x,1)==32 && size(x,2)==32 && size(x,3)==3,'Input must be 32x32x3xN');
  for k=1:3
    sz=size4(x); [cols,ho,wo]=patches(x);
    a=bsxfun(@plus,net.conv{k}.W*cols,net.conv{k}.b);
    if nargout>1, c.conv{k}=struct('sz',sz,'cols',cols,'a',a); end
    x=permute(reshape(max(a,0),size(a,1),ho,wo,sz(4)),[2 3 1 4]);
  end
  if nargout>1, c.feature_size=size4(x); end
  x=reshape(x,4*4*64,[]);
  for k=1:3
    if nargout>1, c.fc{k}.x=x; end
    a=bsxfun(@plus,net.fc{k}.W*x,net.fc{k}.b);
    if nargout>1, c.fc{k}.a=a; end
    if k<3, x=max(a,0); else, x=a; end
  end
  logits=x;
end
function [loss,g,stats,dx]=loss_grad(net,x,y,decay)
  if nargin<4, decay=0; end
  [z,c]=forward(net,x); y=double(y(:)'); n=size(z,2);
  assert(numel(y)==n && all(y>=1 & y<=45 & y==fix(y)),'Expected labels 1..45');
  z=double(z); z=bsxfun(@minus,z,max(z,[],1));
  logp=bsxfun(@minus,z,log(sum(exp(z),1)));
  target=sub2ind(size(z),y,1:n); ce=-mean(logp(target));
  [~,pred]=max(z,[],1); stats=struct('cross_entropy',ce,'accuracy',mean(pred==y));
  reg=0;
  for f={'conv','fc'}
    for k=1:numel(net.(f{1})), reg=reg+sum(double(net.(f{1}){k}.W(:)).^2); end
  end
  loss=ce+.5*decay*reg; stats.objective=loss;
  dz=exp(logp); dz(target)=dz(target)-1; dz=cast(dz/n,class(x));
  for k=3:-1:1
    if k<3, dz=dz.*(c.fc{k}.a>0); end
    g.fc{k}.W=dz*c.fc{k}.x'+decay*net.fc{k}.W;
    g.fc{k}.b=sum(dz,2); dz=net.fc{k}.W'*dz;
  end
  dx=reshape(dz,c.feature_size);
  for k=3:-1:1
    dz=reshape(permute(dx,[3 1 2 4]),size(net.conv{k}.W,1),[]).*(c.conv{k}.a>0);
    g.conv{k}.W=dz*c.conv{k}.cols'+decay*net.conv{k}.W;
    g.conv{k}.b=sum(dz,2); dx=unpatch(net.conv{k}.W'*dz,c.conv{k}.sz);
  end
end
function [cols,ho,wo]=patches(x)
  sz=size4(x); h=sz(1); w=sz(2); ci=sz(3); n=sz(4);
  hp=1:2:h; wp=1:2:w; ho=numel(hp); wo=numel(wp);
  xp=zeros(h+2,w+2,ci,n,class(x)); xp(2:h+1,2:w+1,:,:)=x;
  cols=zeros(9*ci,ho*wo*n,class(x)); t=0;
  for j=0:2
    for i=0:2
      t=t+1; v=xp(hp+i,wp+j,:,:);
      cols((t-1)*ci+(1:ci),:)=reshape(permute(v,[3 1 2 4]),ci,[]);
    end
  end
end
function dx=unpatch(dc,sz)
  h=sz(1); w=sz(2); ci=sz(3); n=sz(4); hp=1:2:h; wp=1:2:w;
  dx=zeros(h+2,w+2,ci,n,class(dc)); t=0;
  for j=0:2
    for i=0:2
      t=t+1;
      v=permute(reshape(dc((t-1)*ci+(1:ci),:),ci,numel(hp),numel(wp),n),[2 3 1 4]);
      dx(hp+i,wp+j,:,:)=dx(hp+i,wp+j,:,:)+v;
    end
  end
  dx=dx(2:h+1,2:w+1,:,:);
end
function [net,opt,grad_norm]=update(net,g,opt,lr,clip)
  if nargin<5, clip=5; end
  if isempty(opt)
    opt.t=0; opt.m=g; opt.v=g;
    for f={'conv','fc'}
      for k=1:numel(g.(f{1}))
        for q={'W','b'}
          opt.m.(f{1}){k}.(q{1})(:)=0; opt.v.(f{1}){k}.(q{1})(:)=0;
        end
      end
    end
  end
  ss=0;
  for f={'conv','fc'}
    for k=1:numel(g.(f{1}))
      for q={'W','b'}, ss=ss+sum(double(g.(f{1}){k}.(q{1})(:)).^2); end
    end
  end
  grad_norm=sqrt(ss); factor=min(1,clip/max(grad_norm,1e-20)); opt.t=opt.t+1;
  for field={'conv','fc'}
    f=field{1};
    for k=1:numel(g.(f))
      for param={'W','b'}
        q=param{1}; v=factor*g.(f){k}.(q);
        m=.9*opt.m.(f){k}.(q)+.1*v; vv=.999*opt.v.(f){k}.(q)+.001*(v.^2);
        net.(f){k}.(q)=net.(f){k}.(q)-lr*(m/(1-.9^opt.t))./(sqrt(vv/(1-.999^opt.t))+1e-8);
        opt.m.(f){k}.(q)=m; opt.v.(f){k}.(q)=vv;
      end
    end
  end
end
function n=count(net)
  n=0; for f={'conv','fc'}
    for k=1:numel(net.(f{1})), n=n+numel(net.(f{1}){k}.W)+numel(net.(f{1}){k}.b); end
  end
end
function s=size4(x), s=[size(x,1),size(x,2),size(x,3),size(x,4)]; end
