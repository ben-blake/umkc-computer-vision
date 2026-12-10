function model=tinyvgg_load_model(path)
% Decode FP16 storage to FP32 for Octave's CPU GEMM routines.
  s=load(path,'model'); assert(isfield(s,'model'),'Expected model checkpoint'); model=s.model;
  if strcmp(model.storage,'fp16')
    for field={'conv','fc'}
      f=field{1}; for k=1:numel(model.net.(f))
        for param={'W','b'}
          q=param{1}; model.net.(f){k}.(q)=tinyvgg_fp16('decode',model.net.(f){k}.(q));
        end
      end
    end
  else, assert(strcmp(model.storage,'fp32'),'Unsupported model storage'); end
  assert(numel(model.class_names)==45,'Invalid class names');
end
