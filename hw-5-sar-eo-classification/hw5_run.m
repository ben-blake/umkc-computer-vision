function R = hw5_run(spec)
%hw5_run - Train and test one network configuration
%   R = hw5_run(spec) trains TinyVGG with hw5_train_cnn on the training
%   chips of hw5_data.mat, leaving out the chips hw5_q0_data flagged,
%   chooses the epoch on the validation chips, and predicts the
%   validation and test chips. The result is saved to runs/<spec.name>.mat
%   and returned. spec is a structure with
%
%     name   - the run's file name
%     train  - a structure of Name=Value options for hw5_train_cnn
%     purge  - true to also leave out of training every chip of a track
%              that has a test or validation chip, and every chip
%              identical to one of those, false otherwise. A class that
%              would lose all of its training chips is not purged: class
%              8, whose single track has test chips, and class 6, whose
%              one training track has validation chips.
%     init   - the name of a finished run to start from, or ""
%     targetsFile - a MAT-file whose variable targets is passed to
%              hw5_train_cnn as Targets, or ""
%
%   See also hw5_train_cnn, hw5_run_queue, hw5_q1_cnn

%   Homework 5 - one network run.

arguments
    spec (1,1) struct
end

cfg = hw5_config();
spec = iDefaults(spec);
fprintf("=== %s ===\n", spec.name);
D = load(cfg.dataFile, "sar", "eo", "T");
T = D.T;
D.label = T.label;
D.track = T.track;

testIdx = find(T.split == "test");
valIdx = find(T.split == "val");
isTrain = T.split == "train" & ~T.dropTrain;
if spec.purge
    held = T.split ~= "train";
    heldTracks = unique(T.label(held) * 1e6 + T.track(held));
    heldPairs = unique(T.pairGroup(held));
    purged = ismember(T.label * 1e6 + T.track, heldTracks) | ismember(T.pairGroup, heldPairs);
    for c = 0:9
        inClass = isTrain & T.label == c;
        if ~any(inClass & ~purged)
            purged(inClass) = false;
            fprintf("class %d has no training chips outside the held-out tracks; not purged\n", c);
        end
    end
    fprintf("purge leaves out %d training chips of held-out tracks\n", sum(isTrain & purged));
    isTrain = isTrain & ~purged;
end
trainIdx = find(isTrain);
fprintf("train %d, val %d, test %d\n", numel(trainIdx), numel(valIdx), numel(testIdx));

args = namedargs2cell(spec.train);
if spec.init ~= ""
    I = load(fullfile(cfg.runsDir, spec.init + ".mat"), "model");
    args = [args {"InitialNet", I.model.net}];
end
if spec.targetsFile ~= ""
    G = load(spec.targetsFile, "targets");
    args = [args {"Targets", G.targets}];
end
model = hw5_train_cnn(D, trainIdx, valIdx, args{:});

inputs = @(idx) hw5_inputs(D.sar(:, :, idx), D.eo(:, :, idx), cfg.inputSize, model.modality);
Xtest = inputs(testIdx);
Xval = inputs(valIdx);
R = struct();
R.spec = spec;
R.model = model;
R.trainIdx = trainIdx;
R.valIdx = valIdx;
R.testIdx = testIdx;
[R.pTest, R.embTest, R.pTargetTest] = hw5_predict_cnn(model, Xtest);
R.pTestLast = hw5_predict_cnn(model, Xtest, Net="last");
[R.pVal, R.embVal] = hw5_predict_cnn(model, Xval);
[~, R.predTest] = max(R.pTest, [], 2);
R.predTest = R.predTest - 1;
R.yTest = T.label(testIdx);
R.accTest = mean(R.predTest == R.yTest);
[~, pv] = max(R.pVal, [], 2);
R.accVal = mean(pv - 1 == T.label(valIdx));
fprintf("%s: best epoch %d, validation %.2f%%, test %.2f%% (error %.2f%%)\n", ...
    spec.name, model.bestEpoch, 100 * R.accVal, 100 * R.accTest, 100 * (1 - R.accTest));

if ~isfolder(cfg.runsDir)
    mkdir(cfg.runsDir);
end
model = R.model; %#ok<NASGU>
save(fullfile(cfg.runsDir, spec.name + ".mat"), "-struct", "R");
end

function spec = iDefaults(spec)
defaults = struct("train", struct(), "purge", false, "init", "", "targetsFile", "");
for f = string(fieldnames(defaults))'
    if ~isfield(spec, f)
        spec.(f) = defaults.(f);
    end
end
spec.name = string(spec.name);
spec.init = string(spec.init);
spec.targetsFile = string(spec.targetsFile);
end
