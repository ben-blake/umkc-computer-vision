function tinyvgg_save(path,name,value)
% Atomic replacement keeps the last valid checkpoint until a save completes.
  old=rng(); keep_rng=onCleanup(@() rng(old));
  tmp=[tempname(fileparts(path)) '.mat'];
  cleanup=onCleanup(@() remove_tmp(tmp)); payload.(name)=value;
  save('-mat7-binary',tmp,'-struct','payload');
  [ok,msg]=movefile(tmp,path,'f'); assert(ok,msg);
end
function remove_tmp(path)
  if exist(path,'file'), delete(path); end
end
