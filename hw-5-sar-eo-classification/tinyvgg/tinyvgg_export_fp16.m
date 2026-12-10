function info=tinyvgg_export_fp16(source,destination)
% Export weights/biases as real IEEE FP16 bit patterns stored in uint16 arrays.
  s=load(source,'model'); assert(isfield(s,'model'),'Expected an inference model'); model=s.model;
  assert(strcmp(model.storage,'fp32'),'Export source must contain FP32 master weights');
  count=0; ss=0; maxerr=0;
  for field={'conv','fc'}
    f=field{1}; for k=1:numel(model.net.(f))
      for param={'W','b'}
        q=param{1}; w=model.net.(f){k}.(q);
        h=tinyvgg_fp16('encode',w); decoded=tinyvgg_fp16('decode',h);
        assert(all(isfinite(decoded(:))),'FP16 overflow: export rejected');
        err=double(decoded)-double(w); ss=ss+sum(err(:).^2); maxerr=max(maxerr,max(abs(err(:))));
        count=count+numel(w); model.net.(f){k}.(q)=h;
      end
    end
  end
  model.storage='fp16'; model.training_precision='fp32';
  model.fp16_format='IEEE 754 binary16, uint16 bit patterns, round nearest ties even';
  info=struct('parameters',count,'weight_bytes',2*count,'fp32_weight_bytes',4*count, ...
    'weight_rmse',sqrt(ss/count),'max_abs_weight_error',maxerr);
  model.export_info=info; tinyvgg_save(destination,'model',model);
end
