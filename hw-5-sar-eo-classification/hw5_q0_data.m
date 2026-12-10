%hw5_q0_data - Split the SAR/EO data by the common test conditions
%   Lists track2.zip, checks that every SAR chip has an EO chip with the
%   same path, and splits each class by the common test conditions. The
%   chips of a class are put in order of their track ID and then their
%   image ID, both as numbers, and the last cfg.nTest are the test set.
%   The cfg.nVal chips just before them are a validation set, used to
%   choose a checkpoint or a setting and never to report a result, and
%   everything before that is training data. The archive is extracted to
%   cfg.dataDir the first time. All 456,716 pairs are read and saved with
%   their split, class, track and image ID to hw5_data.mat. The EO chips
%   are all 32 by 32. Most SAR chips are 56 by 56, but about a fifth are
%   between 48 and 60 pixels square; those are resized to 56 by 56 with
%   bicubic interpolation and their size kept in T.sarSize. The test and
%   validation file lists are written to results/ with their SHA-256.
%
%   It also flags two kinds of bad training chips, which the networks
%   and models leave out of training but which stay in the test set as
%   the conditions define it: SAR chips that are nearly constant, and
%   SAR chips whose pixels are identical to a chip of another class.
%
%   See also hw5_config, hw5_q1_cnn

%   Homework 5, data preparation.

clear; clc;
cfg = hw5_config();

% The listing comes from the archive itself, so the split does not depend
% on how a file system happens to order a folder.
[status, out] = system(sprintf('unzip -Z1 "%s"', cfg.zipFile));
assert(status == 0, "hw5_q0_data:unzip", "Could not list %s.", cfg.zipFile);
entries = splitlines(string(out));
pattern = "^track2/(SAR|EO)/train/(\d)/(\d+)/Gotcha(\d+)\.png$";
keep = ~cellfun(@isempty, regexp(entries, pattern, "once"));
entries = entries(keep);
isSar = startsWith(entries, "track2/SAR/");
fprintf("%d SAR and %d EO training chips in the archive\n", sum(isSar), sum(~isSar));

% Every SAR chip needs its EO partner at the same path.
relSar = sort(extractAfter(entries(isSar), "track2/SAR/"));
relEo = sort(extractAfter(entries(~isSar), "track2/EO/"));
assert(isequal(relSar, relEo), "hw5_q0_data:unpaired", "SAR and EO files do not pair up.");

% One row per pair. Track IDs have 4 or 5 digits, so the order is taken
% from the numbers; sorting the paths as text would put track 9982 after
% track 54951.
parts = split(relSar, "/");                    % train / class / track / file
T = table(double(parts(:, 2)), double(parts(:, 3)), ...
    double(extractBetween(parts(:, 4), "Gotcha", ".png")), relSar, ...
    VariableNames=["label" "track" "imageId" "file"]);
T = sortrows(T, ["label" "track" "imageId"]);
n = height(T);
nClass = numel(cfg.classNames);
counts = accumarray(T.label + 1, 1, [nClass 1]);
nTracks = accumarray(T.label + 1, T.track, [nClass 1], @(t) numel(unique(t)));
fprintf("class  chips    tracks\n");
fprintf("%5d  %7d  %6d\n", [(0:nClass-1)' counts nTracks]');

T.split = repmat("train", n, 1);
for c = 0:nClass-1
    idx = find(T.label == c);                  % in track, image order
    T.split(idx(end-cfg.nTest+1:end)) = "test";
    T.split(idx(end-cfg.nTest-cfg.nVal+1:end-cfg.nTest)) = "val";
end
fprintf("train %d, val %d, test %d\n", sum(T.split == "train"), sum(T.split == "val"), sum(T.split == "test"));

% Extract once, then read every pair. The reads run on the workers of a
% pool if one is open, as in a batch job with a pool, and in this session
% otherwise; the script never starts a pool itself.
if ~isfolder(fullfile(cfg.dataDir, "track2"))
    fprintf("extracting %s to %s\n", cfg.zipFile, cfg.dataDir);
    status = system(sprintf('unzip -q -n "%s" -d "%s"', cfg.zipFile, cfg.dataDir));
    assert(status == 0, "hw5_q0_data:unzip", "Could not extract %s.", cfg.zipFile);
end
sarFiles = fullfile(cfg.dataDir, "track2", "SAR", T.file);
eoFiles = fullfile(cfg.dataDir, "track2", "EO", T.file);
sar = zeros(56, 56, n, "uint8");
eo = zeros(32, 32, n, "uint8");
sarSize = zeros(n, 1);
pool = gcp("nocreate");
nWorkers = 0;
if ~isempty(pool)
    nWorkers = pool.NumWorkers;
end
timer = tic;
parfor (i = 1:n, nWorkers)
    s = imread(sarFiles(i));
    sarSize(i) = size(s, 1);
    if ~isequal(size(s), [56 56])
        s = imresize(s, [56 56]);
    end
    sar(:, :, i) = s;
    eo(:, :, i) = imread(eoFiles(i));
end
fprintf("read %d SAR/EO pairs in %.0f s\n", n, toc(timer));
T.sarSize = sarSize;
[sizes, ~, k] = unique(sarSize);
fprintf("SAR chip size %2d: %6d chips\n", [sizes accumarray(k, 1)]');

% Identical chips. Two keys per chip from integer weights, which are exact
% in double precision, group the candidates, and every group is then
% checked pixel by pixel.
sarGroup = iDuplicates(reshape(sar, [], n));
eoGroup = iDuplicates(reshape(eo, [], n));
[~, ~, pairGroup] = unique([sarGroup eoGroup], "rows");
groupLabels = accumarray(sarGroup, T.label, [], @(l) numel(unique(l)));
T.crossLabel = groupLabels(sarGroup) > 1;
sd = zeros(n, 1);
for s = 1:20000:n
    k = s:min(s + 19999, n);
    sd(k) = std(double(reshape(sar(:, :, k), [], numel(k))), 0, 1)';
end
T.nearConstant = sd < 1;
T.dropTrain = T.split == "train" & (T.crossLabel | T.nearConstant);
nPairDup = sum(accumarray(pairGroup, T.track, [], @(t) numel(unique(t))) > 1);
fprintf("near-constant SAR chips %d, SAR chips identical to one of another class %d\n", ...
    sum(T.nearConstant), sum(T.crossLabel));
fprintf("left out of training %d; SAR/EO pairs identical under two track IDs: %d groups\n", ...
    sum(T.dropTrain), nPairDup);
T.sarGroup = sarGroup;
T.pairGroup = pairGroup;

% The test and validation lists, as the instructor's tinyvgg_manifest does.
if ~isfolder(cfg.resultsDir)
    mkdir(cfg.resultsDir);
end
for s = ["test" "val"]
    file = fullfile(cfg.resultsDir, s + "_manifest.csv");
    writetable(T(T.split == s, ["file" "label" "track" "imageId"]), file);
    [~, sha] = system(sprintf('shasum -a 256 "%s"', file));
    fprintf("%s manifest sha256 %s\n", s, extractBefore(string(sha), " "));
end

save(cfg.dataFile, "sar", "eo", "T", "counts", "nTracks");
fprintf("saved %s\n", cfg.dataFile);

function g = iDuplicates(P)
% Group index of every column of the uint8 matrix P; identical columns,
% and only those, share a group.
rng(1);
w = randi(2^20, 2, size(P, 1));
keys = zeros(size(P, 2), 2);
for s = 1:20000:size(P, 2)
    k = s:min(s + 19999, size(P, 2));
    keys(k, :) = (w * double(P(:, k)))';
end
[~, ~, g] = unique(keys, "rows");
% Split any group whose members are not all identical, so a collision of
% the keys cannot merge two different chips.
members = accumarray(g, (1:numel(g))', [], @(i) {i});
next = max(g);
for gg = find(cellfun(@numel, members) > 1)'
    [~, ~, sub] = unique(P(:, members{gg})', "rows");
    if any(sub > 1)
        g(members{gg}(sub > 1)) = next + sub(sub > 1) - 1;
        next = next + max(sub) - 1;
    end
end
[~, ~, g] = unique(g);
end
