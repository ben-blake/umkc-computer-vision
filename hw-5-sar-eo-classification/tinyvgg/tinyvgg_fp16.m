function y=tinyvgg_fp16(action,x)
% IEEE 754 binary16 storage. Octave arithmetic remains FP32 after decoding.
% Encoding input is FP32. Rounding is round-to-nearest, ties-to-even.
  switch action
    case 'encode', y=encode(x);
    case 'decode', y=decode(x);
    case 'round', y=decode(encode(x));
    otherwise, error('Unknown FP16 action');
  end
end
function h=encode(x)
  shape=size(x); x=single(x(:)); a=abs(double(x));
  u=typecast(x,'uint32'); signbits=uint16(bitshift(bitand(u,uint32(2147483648)),-16));
  code=zeros(size(a));
  sub=a<2^-14; code(sub)=even(a(sub)*2^24);
  normal=a>=2^-14 & a<65520;
  e=floor(log2(a(normal))); m=even((a(normal)./(2.^e)-1)*1024);
  code(normal)=(e+15)*1024+m;
  code(a>=65520)=31744; code(isnan(a))=32256;
  h=reshape(bitor(signbits,uint16(code)),shape);
end
function x=decode(h)
  assert(isa(h,'uint16'),'FP16 storage must be uint16'); shape=size(h); h=h(:);
  signbit=bitand(h,uint16(32768)); mag=double(bitand(h,uint16(32767)));
  e=floor(mag/1024); m=mod(mag,1024); v=zeros(size(mag),'single');
  sub=e==0; v(sub)=single(m(sub)*2^-24);
  normal=e>=1 & e<=30; v(normal)=single((1+m(normal)/1024).*2.^(e(normal)-15));
  v(e==31 & m==0)=Inf; v(e==31 & m~=0)=NaN;
  bits=typecast(v,'uint32'); bits=bitor(bits,bitshift(uint32(signbit),16));
  x=reshape(typecast(bits,'single'),shape);
end
function y=even(x)
  lo=floor(x); frac=x-lo;
  y=lo+(frac>.5 | (frac==.5 & mod(lo,2)==1));
end
