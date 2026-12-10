%hw5_q3_triplet - Label splitting and the triplet loss, the results
%   Collects the Q3 runs of hw5_specs("q3") from runs/. Every run uses
%   the same PK minibatches, so the steps can be taken one at a time:
%   PK sampling with the 10 classes, the appearance labels of
%   hw5_q3_labels with L = 2, 4 and 8 leaves per class, the L = 4 leaves
%   shuffled within each class, and then the batch-hard triplet loss on
%   top of the L = 4 labels for two weights and two margins, with
%   positives of the same appearance label or of the same class. The
%   configuration with the best validation accuracy is the Q3 method.
%   Seed-to-seed variation is measured separately, with five seeds of
%   every configuration on a Colab GPU (colab/hw5_colab.py). The
%   embeddings are also tested directly: the 128-dimensional fc2 output
%   of each test chip is classified by its nearest training chip, with
%   and without the training chips of the test chip's own track.
%
%   See also hw5_q3_labels, hw5_specs, hw5_train_cnn, hw5_q1_cnn

%   Homework 5, Q3 - label splitting and triplet loss.

clear; clc;
cfg = hw5_config();
load(cfg.dataFile, "sar", "eo", "T");
names = cfg.classNames;
nClass = numel(names);
getRun = @(name) load(fullfile(cfg.runsDir, name + ".mat"));
testIdx = find(T.split == "test");
valIdx = find(T.split == "val");
yTest = T.label(testIdx);
yVal = T.label(valIdx);

%% Every Q3 run, seed 0
specs = hw5_specs("q3");
specs = specs(cellfun(@(s) endsWith(s.name, "_s0"), specs));
n = numel(specs);
runs = table('Size', [n 9], 'VariableTypes', ["string" "double" "string" "double" "double" ...
    "string" "double" "double" "double"], 'VariableNames', ["name" "leaves" "labels" ...
    "weight" "margin" "positive" "bestEpoch" "valAcc" "testAcc"]);
predTest = zeros(numel(testIdx), n);
for k = 1:n
    s = specs{k};
    r = getRun(s.name);
    o = r.model.opts;
    L = size(r.model.toClass, 1) / nClass;
    labels = "classes";
    if contains(s.name, "random")
        labels = "shuffled leaves";
    elseif L > 1
        labels = "appearance";
    end
    positive = "";
    if o.TripletWeight > 0
        positive = o.TripletPositive;
        if L == 1
            positive = "class";
        end
    end
    runs(k, :) = {s.name, L, labels, o.TripletWeight, o.Margin * (o.TripletWeight > 0), ...
        positive, r.model.bestEpoch, r.accVal, r.accTest};
    predTest(:, k) = r.predTest;
end
disp(runs)

% The Q3 method: the best validation accuracy among the runs with
% appearance labels, the smaller test set never looked at. A tie goes to
% the run listed first, the simpler one.
cand = find(runs.labels == "appearance");
[~, at] = max(runs.valAcc(cand));
chosen = runs.name(cand(at));
fprintf("chosen by validation: %s\n", chosen);

q1 = load("hw5_q1_results.mat", "acc");
fprintf("Q1 SAR+EO, class-balanced, seed 0: test %.1f%%; chosen Q3 run %s: test %.1f%%\n", ...
    100 * q1.acc(1, 1), chosen, 100 * runs.testAcc(runs.name == chosen));

% Exact McNemar tests on the test chips, seed 0: the method against the
% PK baseline and against Q1, and the steps of the ablation.
r1 = getRun("q1_both_s0");
pick = @(name) predTest(:, runs.name == name);
cmp = {chosen, "q3_pk_s0"; chosen, "q1_both_s0"; "q3_split_L4_s0", "q3_pk_s0"; ...
    "q3_split_L4_s0", "q3_split_L4random_s0"; "q3_pk_triplet_s0", "q3_pk_s0"};
mc = table('Size', [size(cmp, 1) 5], 'VariableTypes', ["string" "double" "double" "double" "double"], ...
    'VariableNames', ["pair" "onlyA" "onlyB" "p" "pHolm"]);
for q = 1:size(cmp, 1)
    pa = iPred(cmp{q, 1}, pick, r1);
    pb = iPred(cmp{q, 2}, pick, r1);
    [p, oa, ob] = hw5_mcnemar(pa, pb, yTest);
    mc(q, 1:4) = {string(cmp{q, 1}) + " vs " + string(cmp{q, 2}), oa, ob, p};
end
mc.pHolm = iHolm(mc.p);
disp(mc)

rc = getRun(chosen);
cm = confusionmat(yTest, rc.predTest, Order=0:nClass-1);
[err, ci] = binofit(sum(rc.predTest ~= yTest), numel(yTest));
[~, pv] = max(rc.pVal, [], 2);
cmVal = confusionmat(yVal, pv - 1, Order=0:nClass-1);
fprintf("%s: test error %.1f%% (95%% CI %.1f-%.1f%%)\n", chosen, 100 * err, 100 * ci);
perClass = diag(cm)' / cfg.nTest;
fprintf("per-class test accuracy (%%): %s\n", mat2str(round(100 * perClass)));

%% The embeddings, classified by the nearest training chip
% The gallery is a class-balanced sample of up to cfg.pcaPerClass
% training chips per class. A test chip is classified by its nearest
% gallery chip in the fc2 embedding, once with the whole gallery and
% once without the gallery chips of its own track. Class 8 has a single
% track, so its 50 test chips then have no gallery chip of their class
% and count as errors.
rng(cfg.seed);
gallery = zeros(0, 1);
for c = 0:nClass-1
    pool = r1.trainIdx(T.label(r1.trainIdx) == c);
    gallery = [gallery; pool(randperm(numel(pool), min(cfg.pcaPerClass, numel(pool))))]; %#ok<AGROW>
end
key = T.label * 1e6 + T.track;
sameTrack = key(testIdx) == key(gallery)';
emb = struct([]);
embRuns = ["q1_both_s0" "q3_pk_s0" "q3_split_L4_s0" "q3_pk_triplet_s0" chosen];
embRuns = unique(embRuns, "stable");
for k = 1:numel(embRuns)
    r = getRun(embRuns(k));
    Xg = hw5_inputs(sar(:, :, gallery), eo(:, :, gallery), cfg.inputSize, r.model.modality);
    [~, Eg] = hw5_predict_cnn(r.model, Xg);
    D = pdist2(r.embTest, Eg);
    [~, nn] = min(D, [], 2);
    emb(k).name = embRuns(k);
    emb(k).acc = mean(T.label(gallery(nn)) == yTest);
    D(sameTrack) = Inf;
    [dmin, nn] = min(D, [], 2);
    ok = isfinite(dmin);
    emb(k).accOther = mean(T.label(gallery(nn(ok))) == yTest(ok));
    emb(k).nOther = sum(ok);
    emb(k).softmax = r.accTest;
    fprintf("%-28s softmax %.1f%% | 1-NN embedding %.1f%% | 1-NN, other tracks only %.1f%% of %d chips\n", ...
        emb(k).name, 100 * emb(k).softmax, 100 * emb(k).acc, 100 * emb(k).accOther, emb(k).nOther);
end

%% Figures
fig = figure(Name="Q3 confusion", Position=[60 60 1000 500]);
tl = tiledlayout(fig, 1, 2, TileSpacing="compact", Padding="compact");
hw5_plot_confusion(nexttile(tl), cm, names, sprintf("test, 500 chips: accuracy %.1f%%, error %.1f%%", ...
    100 * (1 - err), 100 * err));
hw5_plot_confusion(nexttile(tl), cmVal, names, sprintf("validation, 500 chips: accuracy %.1f%%", ...
    100 * trace(cmVal) / sum(cmVal(:))));
title(tl, "Q3 method, seed 0: " + iDescribe(chosen));
hw5_save_figure(fig, "q3_confusion.png");

% Training of the chosen run: cross-entropy, triplet loss and the share of
% anchors with a nonzero hinge, and the mean hardest distances.
h = rc.model.history;
fig = figure(Name="Q3 training", Position=[60 60 1300 380]);
tl = tiledlayout(fig, 1, 3, TileSpacing="compact", Padding="compact");
ax = nexttile(tl);
nIt = numel(rc.model.iterLoss) / height(h);
plot(ax, (1:numel(rc.model.iterLoss)) / nIt, movmean(rc.model.iterLoss, 200), "k");
hold(ax, "on");
plot(ax, h.epoch, h.trainCE, "o-", MarkerSize=3);
plot(ax, [0; h.epoch], [rc.model.initialVal(1); h.valCE], "s-", MarkerSize=3);
hold(ax, "off");
xlabel(ax, "epoch"); ylabel(ax, "loss");
legend(ax, ["total, 200-minibatch mean" "cross-entropy, appearance labels" "validation cross-entropy, classes"]);
title(ax, "loss"); grid(ax, "on");
ax = nexttile(tl);
yyaxis(ax, "left");
plot(ax, h.epoch, h.triplet, "o-", MarkerSize=3);
ylabel(ax, "triplet loss");
yyaxis(ax, "right");
plot(ax, h.epoch, 100 * h.active, "s-", MarkerSize=3);
ylabel(ax, "anchors with a nonzero hinge (%)");
xlabel(ax, "epoch"); title(ax, "batch-hard triplet loss"); grid(ax, "on");
ax = nexttile(tl);
plot(ax, h.epoch, h.dPos, "o-", h.epoch, h.dNeg, "s-", MarkerSize=3);
xlabel(ax, "epoch"); ylabel(ax, "distance on the unit sphere");
legend(ax, ["hardest positive" "hardest negative"], Location="best");
title(ax, "mean hardest distances in a minibatch"); grid(ax, "on");
hw5_save_figure(fig, "q3_training.png");

% The test embeddings in 2-D: the Q1 network, the Q3 method and PK with
% the triplet loss on class positives, the run whose embedding transfers
% best to other vehicles.
fig = figure(Name="Q3 embedding", Position=[60 60 1500 500]);
tl = tiledlayout(fig, 1, 3, TileSpacing="compact", Padding="compact");
colors = [0.12 0.47 0.71; 1.00 0.50 0.05; 0.17 0.63 0.17; 0.84 0.15 0.16; 0.58 0.40 0.74; ...
    0.55 0.34 0.29; 0.89 0.47 0.76; 0.50 0.50 0.50; 0.74 0.74 0.13; 0.09 0.75 0.81];   % 10 distinct
show = {r1, "Q1: softmax, 10 classes"; rc, "Q3 method: " + iDescribe(chosen); ...
    getRun("q3_pk_triplet_s0"), "Q3: " + iDescribe("q3_pk_triplet_s0")};
for j = 1:3
    rng(cfg.seed);
    Y = tsne(double(show{j, 1}.embTest), Distance="cosine", Perplexity=30);
    ax = nexttile(tl);
    gscatter(ax, Y(:, 1), Y(:, 2), yTest, colors, ".", 10, "off");
    title(ax, show{j, 2}, FontSize=9);
    axis(ax, "off");
end
lg = legend(ax, compose("%d %s", (0:nClass-1)', names(:)), FontSize=8);
lg.Layout.Tile = "east";
title(tl, "t-SNE of the fc2 embeddings of the 500 test chips, seed 0");
hw5_save_figure(fig, "q3_embedding.png");

save("hw5_q3_results.mat", "runs", "chosen", "mc", "cm", "cmVal", ...
    "err", "ci", "perClass", "emb", "gallery");

function p = iPred(name, pick, r1)
if name == "q1_both_s0"
    p = r1.predTest;
else
    p = pick(string(name));
end
end

function q = iHolm(p)
% Holm step-down adjusted p-values.
[ps, order] = sort(p(:));
m = numel(ps);
adj = min(1, cummax((m - (1:m)' + 1) .* ps));
q = zeros(m, 1);
q(order) = adj;
end

function s = iDescribe(name)
% A readable description of a Q3 run name.
name = regexprep(string(name), "_s\d+$", "");
tok = regexp(name, "w([\d.]+)_m([\d.]+)", "tokens", "once");
switch true
    case name == "q3_pk"
        s = "PK, 10 classes";
    case name == "q3_split_L4random"
        s = "shuffled leaves, L = 4";
    case startsWith(name, "q3_split_L")
        s = "appearance labels, L = " + extractAfter(name, "q3_split_L");
    case name == "q3_triplet_class"
        s = "L = 4 and triplet, class positives";
    case name == "q3_pk_triplet"
        s = "PK, 10 classes and triplet, class positives";
    case ~isempty(tok)
        s = "L = 4 and triplet, weight " + tok{1} + ", margin " + tok{2};
    otherwise
        s = name;
end
end
