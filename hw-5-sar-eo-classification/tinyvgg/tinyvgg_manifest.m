function tinyvgg_manifest(d,split,out)
% Auditable class ordering and exact path assignments for the chosen run.
  fid=fopen(fullfile(out,'classes.txt'),'w'); assert(fid>=0);
  for k=1:45, fprintf(fid,'%d\t%s\n',k,d.class_names{k}); end; fclose(fid);
  fid=fopen(fullfile(out,'split_manifest.csv'),'w'); assert(fid>=0);
  fprintf(fid,'split,class_index,class_name,image_number,path\n');
  for field={'train','val','test'}
    f=field{1}; for i=split.(f)
      c=double(d.labels(i)); escaped=strrep(d.paths{i},'"','""');
      fprintf(fid,'%s,%d,%s,%03d,"%s"\n',f,c,d.class_names{c},d.numbers(i),escaped);
    end
  end
  fclose(fid);
end
