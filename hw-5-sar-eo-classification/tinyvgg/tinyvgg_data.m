function d=tinyvgg_data(cfg)
% Load/downscale original images in memory only, preserving the user's fixed numeric file split.
  pkg load image;
  root=canonicalize_file_name(cfg.dataset); assert(~isempty(root),'Dataset directory missing');
  listing=dir(root); listing=listing([listing.isdir]);
  names={listing.name}; names=names(~ismember(names,{'.','..'})); names=sort(names);
  assert(numel(names)==45,'Expected exactly 45 class directories');
  paths=cell(1,45*700); labels=zeros(1,45*700,'uint8'); numbers=zeros(1,45*700,'uint16');
  signatures=cell(1,45*700);
  for c=1:45
    files=dir(fullfile(root,names{c},'*.jpg')); assert(numel(files)==700,'Expected 700 JPGs per class');
    found=false(1,700);
    for j=1:numel(files)
      tok=regexp(files(j).name,['^' names{c} '_(\d{3})\.jpg$'],'tokens','once');
      assert(~isempty(tok),['Unexpected filename: ' files(j).name]); num=str2double(tok{1});
      assert(num>=1&&num<=700&&~found(num),'Missing, duplicate, or invalid image number'); found(num)=true;
      i=(c-1)*700+num; paths{i}=fullfile(root,names{c},files(j).name);
      labels(i)=uint8(c); numbers(i)=uint16(num);
      signatures{i}=sprintf('%s/%s:%d:%.12f',names{c},files(j).name,files(j).bytes,files(j).datenum);
    end
    assert(all(found),'Incomplete class');
  end
  fingerprint=hash('sha256',[root '\n' strjoin(signatures,'\n')]);
  fprintf('Loading original 256x256 images with 8x downscaling to 32x32 in RAM; no resized dataset is written.\n'); fflush(stdout);
  % Ephemeral RAM buffer only: always load directly from the original JPGs.
  images=zeros(32,32,3,numel(paths),'uint8'); timer=tic(); grayscale_paths={};
  for i=1:numel(paths)
    im=imread(paths{i});
    if ndims(im)==2, grayscale_paths{end+1}=paths{i}; im=repmat(im,[1 1 3]); end
    assert(isa(im,'uint8') && isequal(size(im),[256 256 3]),['Expected 256x256 RGB uint8: ' paths{i}]);
    images(:,:,:,i)=imresize(im,[32 32],'bicubic','Antialiasing',true);
    if mod(i,3500)==0, fprintf('  resized %d/31500 | %.1fs\n',i,toc(timer)); fflush(stdout); end
  end
  d=struct('images',images,'labels',labels,'numbers',numbers,'paths',{paths}, ...
    'grayscale_paths',{grayscale_paths},'class_names',{names},'fingerprint',fingerprint,'version',2,'dataset_root',root);
  fprintf('Loaded 31,500 images in RAM (32x32 RGB).\n'); fflush(stdout);
end
