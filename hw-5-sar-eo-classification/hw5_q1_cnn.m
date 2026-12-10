%hw5_q1_cnn - Baseline 1, TinyVGG with the softmax loss on SAR and EO
%   Collects the Q1 runs of hw5_specs("q1") from runs/ and makes the
%   figures and numbers of the report: one SAR/EO pair of every class,
%   the network diagram, the training loss and accuracy, the confusion
%   matrices of the 500 test chips and of the 500 validation chips, and
%   the error rate with its 95% Clopper-Pearson interval. The two-channel
%   network is compared with SAR alone and EO alone over three seeds,
%   with exact McNemar tests on the test chips (Holm-corrected). The
%   other runs answer three side questions: what class balancing is
%   worth against natural sampling, with and without the logit
%   adjustment of Menon et al. (2021); what drawing a track first and
%   then a chip is worth, the entity-balanced sampling of the winning
%   PBVS 2026 team; how much of the accuracy comes from test chips whose
%   track also has training chips; and whether starting SAR from the EO
%   network helps. The three seeds of each modality are also averaged as
%   an ensemble.
%
%   See also hw5_specs, hw5_run, hw5_train_cnn, getTinyVGG

%   Homework 5, Q1.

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

%% The data: one SAR/EO pair of every class, the first test chip
fig = figure(Name="Q1 data", Position=[60 60 1200 290]);
tl = tiledlayout(fig, 2, nClass, TileSpacing="tight", Padding="compact");
for c = 0:nClass-1
    i = testIdx(find(yTest == c, 1));
    ax = nexttile(tl, c + 1);
    imshow(sar(:, :, i), Parent=ax);
    title(ax, replace(sprintf("%d %s", c, names(c + 1)), " w/", newline + "w/"), FontSize=8);
    ax = nexttile(tl, nClass + c + 1);
    imshow(eo(:, :, i), Parent=ax);
    xlabel(ax, sprintf("track %d", T.track(i)), FontSize=7);
    ax.XLabel.Visible = "on";
end
ylabel(nexttile(tl, 1), "SAR 56x56");
ylabel(nexttile(tl, nClass + 1), "EO 32x32");
for k = [1 nClass+1]
    ax = nexttile(tl, k);
    ax.YLabel.Visible = "on";
end
title(tl, "The first test chip of every class");
hw5_save_figure(fig, "q1_data.png");

%% The network diagram
net = getTinyVGG([cfg.inputSize 2], nClass);
L = net.Learnables;
layerNames = ["input" "conv1" "conv2" "conv3" "fc1" "fc2" "fc3"];
params = zeros(1, numel(layerNames));
for k = 2:numel(layerNames)
    params(k) = sum(cellfun(@numel, L.Value(L.Layer == layerNames(k))));
end
outSize = ["64x64x2" "32x32x16" "16x16x32" "8x8x64" "256" "128" "10"];
detail = ["SAR, EO" "3x3/2 conv, ReLU" "3x3/2 conv, ReLU" "3x3/2 conv, ReLU" ...
    "fully connected, ReLU" "fully connected, ReLU" "fully connected, softmax"];
fig = figure(Name="Q1 network", Position=[60 60 1250 300]);
ax = axes(fig, Position=[0.01 0.02 0.98 0.86]);
hold(ax, "on");
heights = [64 32 16 8 5 4 3];
for k = 1:numel(layerNames)
    x = (k - 1) * 1.45;
    h = 0.35 + 0.65 * heights(k) / 64;
    rectangle(ax, Position=[x, -h/2, 1.05, h], Curvature=0.08, ...
        FaceColor=[0.88 0.92 0.97], EdgeColor=[0.25 0.35 0.55]);
    text(ax, x + 0.525, 0.07, upper(layerNames(k)), HorizontalAlignment="center", FontWeight="bold", FontSize=9);
    text(ax, x + 0.525, -0.08, outSize(k), HorizontalAlignment="center", FontSize=9);
    text(ax, x + 0.525, -h/2 - 0.1, detail(k), HorizontalAlignment="center", FontSize=8);
    if params(k) > 0
        text(ax, x + 0.525, h/2 + 0.08, sprintf("%s weights", iThousands(params(k))), ...
            HorizontalAlignment="center", FontSize=8, Color=[0.35 0.35 0.35]);
    end
    if k > 1
        quiver(ax, x - 0.4, 0, 0.36, 0, 0, Color="k", MaxHeadSize=0.6, LineWidth=1);
    end
end
axis(ax, "off");
axis(ax, [-0.1, numel(layerNames) * 1.45, -0.75, 0.75]);
title(ax, sprintf("TinyVGG on SAR and EO resized to 64x64 as two channels, %s weights", ...
    iThousands(sum(params))));
hw5_save_figure(fig, "q1_network.png");

%% The modalities over three seeds
mods = ["both" "sar" "eo"];
modName = dictionary(mods, ["SAR+EO" "SAR" "EO"]);
acc = zeros(numel(mods), numel(cfg.seeds));
accVal = acc;
bestEpoch = acc;
pred = cell(numel(mods), numel(cfg.seeds));
pSum = zeros(numel(yTest), nClass, numel(mods));
for mi = 1:numel(mods)
    for si = 1:numel(cfg.seeds)
        r = getRun(sprintf("q1_%s_s%d", mods(mi), cfg.seeds(si)));
        assert(isequal(r.testIdx, testIdx) && isequal(r.yTest, yTest));
        acc(mi, si) = r.accTest;
        accVal(mi, si) = r.accVal;
        bestEpoch(mi, si) = r.model.bestEpoch;
        pred{mi, si} = r.predTest;
        pSum(:, :, mi) = pSum(:, :, mi) + r.pTest;
    end
    fprintf("%-6s test accuracy %s, mean %.2f%% +- %.2f; validation %s; best epochs %s\n", ...
        modName(mods(mi)), mat2str(round(100 * acc(mi, :), 1)), 100 * mean(acc(mi, :)), ...
        100 * std(acc(mi, :)), mat2str(round(100 * accVal(mi, :), 1)), mat2str(bestEpoch(mi, :)));
end

% The seeds averaged: the mean of the three softmax outputs.
ensAcc = zeros(1, numel(mods));
for mi = 1:numel(mods)
    ensAcc(mi) = mean(iArgmax(pSum(:, :, mi)) == yTest);
end
fprintf("ensemble of the three seeds, test accuracy: SAR+EO %.1f%%, SAR %.1f%%, EO %.1f%%\n", 100 * ensAcc);

% The reported network is seed 0 of each modality, fixed before training.
main = struct([]);
for mi = 1:numel(mods)
    r = getRun(sprintf("q1_%s_s0", mods(mi)));
    [~, pv] = max(r.pVal, [], 2);
    main(mi).name = modName(mods(mi));
    main(mi).cm = confusionmat(yTest, r.predTest, Order=0:nClass-1);
    main(mi).cmVal = confusionmat(yVal, pv - 1, Order=0:nClass-1);
    main(mi).errors = sum(r.predTest ~= yTest);
    [main(mi).error, main(mi).ci] = binofit(main(mi).errors, numel(yTest));
    main(mi).perClass = diag(main(mi).cm)' / cfg.nTest;
    main(mi).history = r.model.history;
    main(mi).iterLoss = r.model.iterLoss;
    main(mi).bestEpoch = r.model.bestEpoch;
    main(mi).initialVal = r.model.initialVal;
    main(mi).accLast = mean(iArgmax(r.pTestLast) == yTest);
    fprintf("%-6s seed 0: test error %.1f%% (95%% CI %.1f-%.1f%%), last-epoch network %.1f%% accuracy\n", ...
        main(mi).name, 100 * main(mi).error, 100 * main(mi).ci, 100 * main(mi).accLast);
end
fprintf("per-class test accuracy (%%), seed 0:\n%-26s %7s %7s %7s\n", "class", "SAR+EO", "SAR", "EO");
for c = 1:nClass
    fprintf("%-26s %7.0f %7.0f %7.0f\n", sprintf("%d %s", c - 1, names(c)), ...
        100 * main(1).perClass(c), 100 * main(2).perClass(c), 100 * main(3).perClass(c));
end

% Exact McNemar tests on the test chips, seed 0, Holm over the three.
pairs = [1 2; 1 3; 2 3];
mc = table('Size', [3 5], 'VariableTypes', ["string" "double" "double" "double" "double"], ...
    'VariableNames', ["pair" "onlyA" "onlyB" "p" "pHolm"]);
for q = 1:3
    [p, oa, ob] = hw5_mcnemar(pred{pairs(q, 1), 1}, pred{pairs(q, 2), 1}, yTest);
    mc(q, 1:4) = {modName(mods(pairs(q, 1))) + " vs " + modName(mods(pairs(q, 2))), oa, ob, p};
end
mc.pHolm = iHolm(mc.p);
disp(mc)

%% Training loss and accuracy
fig = figure(Name="Q1 training", Position=[60 60 1300 760]);
tl = tiledlayout(fig, 2, 3, TileSpacing="compact", Padding="compact");
for mi = 1:numel(mods)
    h = main(mi).history;
    nIt = numel(main(mi).iterLoss) / height(h);
    ax = nexttile(tl, mi);
    plot(ax, (1:numel(main(mi).iterLoss)) / nIt, main(mi).iterLoss, Color=[0.75 0.75 0.75]);
    hold(ax, "on");
    plot(ax, (1:numel(main(mi).iterLoss)) / nIt, movmean(main(mi).iterLoss, 200), "k");
    plot(ax, h.epoch, h.trainCE, "o-", MarkerSize=3, Color=[0 0.45 0.74]);
    plot(ax, [0; h.epoch], [main(mi).initialVal(1); h.valCE], "s-", MarkerSize=3, Color=[0.85 0.33 0.1]);
    xline(ax, main(mi).bestEpoch, ":", "kept", LabelVerticalAlignment="middle");
    hold(ax, "off");
    ylim(ax, [0, max(2.5, 1.05 * max(h.valCE))]);
    xlabel(ax, "epoch"); ylabel(ax, "cross-entropy");
    title(ax, main(mi).name + ": training loss");
    legend(ax, ["minibatch" "200-minibatch mean" "training, epoch mean" "validation"], Location="northeast");
    grid(ax, "on");
    ax = nexttile(tl, 3 + mi);
    plot(ax, h.epoch, 100 * h.trainAcc, "o-", MarkerSize=3, Color=[0 0.45 0.74]);
    hold(ax, "on");
    plot(ax, [0; h.epoch], 100 * [main(mi).initialVal(2); h.valAcc], "s-", MarkerSize=3, Color=[0.85 0.33 0.1]);
    xline(ax, main(mi).bestEpoch, ":", "kept", LabelVerticalAlignment="middle");
    hold(ax, "off");
    ylim(ax, [0 100]);
    xlabel(ax, "epoch"); ylabel(ax, "accuracy (%)");
    title(ax, main(mi).name + ": accuracy");
    legend(ax, ["training (class-balanced, augmented)" "validation (500 chips)"], Location="southeast");
    grid(ax, "on");
end
hw5_save_figure(fig, "q1_training.png");

%% Confusion matrices
fig = figure(Name="Q1 confusion", Position=[60 60 1500 500]);
tl = tiledlayout(fig, 1, 3, TileSpacing="compact", Padding="compact");
for mi = 1:numel(mods)
    hw5_plot_confusion(nexttile(tl), main(mi).cm, names, sprintf( ...
        "%s, seed 0: accuracy %.1f%%, error %.1f%%", main(mi).name, ...
        100 * (1 - main(mi).error), 100 * main(mi).error));
end
title(tl, "Q1: TinyVGG, 500 test chips (last 50 of every class)");
hw5_save_figure(fig, "q1_confusion.png");

fig = figure(Name="Q1 validation confusion", Position=[60 60 1500 500]);
tl = tiledlayout(fig, 1, 3, TileSpacing="compact", Padding="compact");
for mi = 1:numel(mods)
    cm = main(mi).cmVal;
    hw5_plot_confusion(nexttile(tl), cm, names, sprintf( ...
        "%s, seed 0: accuracy %.1f%%", main(mi).name, 100 * trace(cm) / sum(cm(:))));
end
title(tl, "Q1: TinyVGG, 500 validation chips (the 50 before the test chips of every class)");
hw5_save_figure(fig, "q1_confusion_val.png");

%% Class balancing against natural sampling
r = getRun("q1_both_natural_s0");
trainIdx = r.trainIdx;
prior = accumarray(T.label(trainIdx) + 1, 1, [nClass 1])' / numel(trainIdx);
nat.acc = r.accTest;
nat.perClass = accumarray(yTest + 1, r.predTest == yTest, [nClass 1])' / cfg.nTest;
% Logit adjustment: divide the posterior by the training prior, which is
% the balanced-error Bayes rule when the model is calibrated.
nat.accAdj = mean(iArgmax(r.pTest ./ prior) == yTest);
nat.accAdjVal = mean(iArgmax(r.pVal ./ prior) == yVal);
nat.accVal = r.accVal;
[nat.p, nat.onlyBal, nat.onlyNat] = hw5_mcnemar(pred{1, 1}, r.predTest, yTest);
fprintf("natural sampling: test %.1f%% (validation %.1f%%), logit-adjusted %.1f%% (%.1f%%); " + ...
    "balanced seed 0 %.1f%%; McNemar %d/%d p = %.3g\n", 100 * nat.acc, 100 * nat.accVal, ...
    100 * nat.accAdj, 100 * nat.accAdjVal, 100 * acc(1, 1), nat.onlyBal, nat.onlyNat, nat.p);
fprintf("natural sampling per-class test accuracy (%%): %s\n", mat2str(round(100 * nat.perClass)));

%% Track-balanced sampling
rk = getRun("q1_both_track_s0");
track.acc = rk.accTest;
track.accVal = rk.accVal;
track.perClass = accumarray(yTest + 1, rk.predTest == yTest, [nClass 1])' / cfg.nTest;
[track.p, track.onlyBal, track.onlyTrack] = hw5_mcnemar(pred{1, 1}, rk.predTest, yTest);
fprintf("track-balanced sampling: test %.1f%% (validation %.1f%%) against %.1f%% class-balanced; McNemar %d/%d p = %.3g\n", ...
    100 * track.acc, 100 * track.accVal, 100 * acc(1, 1), track.onlyBal, track.onlyTrack, track.p);
fprintf("track-balanced per-class test accuracy (%%): %s\n", mat2str(round(100 * track.perClass)));

%% Shared tracks between training and test
% Every test chip is a frame of a track, and the earlier frames of most of
% those tracks are training chips. For each test chip: is its track in
% training, and how many image IDs separate it from the nearest training
% frame of that track.
r0 = getRun("q1_both_s0");
key = T.label * 1e6 + T.track;
trKey = key(r0.trainIdx);
trId = T.imageId(r0.trainIdx);
shared = ismember(key(testIdx), trKey);
gap = inf(numel(testIdx), 1);
for k = find(shared)'
    gap(k) = min(abs(trId(trKey == key(testIdx(k))) - T.imageId(testIdx(k))));
end
correct = r0.predTest == yTest;
fprintf("test chips whose track has training chips: %d of %d; accuracy %.1f%% on those, %.1f%% on the rest\n", ...
    sum(shared), numel(shared), 100 * mean(correct(shared)), 100 * mean(correct(~shared)));
fprintf("test tracks per class: %s\n", mat2str(accumarray(yTest + 1, key(testIdx), [], @(k) numel(unique(k)))'));
edges = [0 10 100 1000 Inf];
for e = 1:numel(edges) - 1
    in = gap > edges(e) & gap <= edges(e + 1) & isfinite(gap);
    fprintf("  image-ID gap (%g, %g]: %3d chips, accuracy %.1f%%\n", edges(e), edges(e + 1), sum(in), 100 * mean(correct(in)));
end
fprintf("  no training frame of the track: %3d chips, accuracy %.1f%%\n", sum(~shared), 100 * mean(correct(~shared)));

% The same network with the held-out tracks purged from training. Class
% 8 has one track and cannot be purged, so it is left out of the
% comparison. Class 6 is not purged either (hw5_run), but its test
% vehicle is not in training in either run, so it stays in.
rp = getRun("q1_both_purged_s0");
keep = yTest ~= 8;
purge.acc9 = mean(rp.predTest(keep) == yTest(keep));
purge.acc9Base = mean(r0.predTest(keep) == yTest(keep));
purge.perClass = accumarray(yTest + 1, rp.predTest == yTest, [nClass 1])' / cfg.nTest;
purge.nTrain = numel(rp.trainIdx);
purge.cm = confusionmat(yTest, rp.predTest, Order=0:nClass-1);
[purge.p, purge.onlyBase, purge.onlyPurged] = hw5_mcnemar(r0.predTest(keep), rp.predTest(keep), yTest(keep));
fprintf("purged held-out tracks (%d training chips): 9-class test accuracy %.1f%% against %.1f%%, McNemar %d/%d p = %.3g\n", ...
    purge.nTrain, 100 * purge.acc9, 100 * purge.acc9Base, purge.onlyBase, purge.onlyPurged, purge.p);
fprintf("purged per-class test accuracy (%%): %s\n", mat2str(round(100 * purge.perClass)));

%% Class 9: the test frames show the vehicle in a pose its training frames do not
% Twelve EO chips each, evenly spaced, of the training frames of the test
% track, the validation frames and the test frames, with the predicted
% class of the SAR+EO network for the test frames.
c9 = 9;
trk = T.track(testIdx(find(yTest == c9, 1)));
sets = {r0.trainIdx(T.label(r0.trainIdx) == c9 & T.track(r0.trainIdx) == trk), ...
    valIdx(yVal == c9), testIdx(yTest == c9)};
rowName = ["training, same track" "validation" "test"];
fig = figure(Name="Q1 class 9", Position=[60 60 1300 420]);
tl = tiledlayout(fig, 3, 12, TileSpacing="tight", Padding="compact");
for i = 1:3
    k = sets{i}(round(linspace(1, numel(sets{i}), 12)));
    for j = 1:12
        ax = nexttile(tl);
        imshow(eo(:, :, k(j)), Parent=ax);
        label = sprintf("%d", T.imageId(k(j)) - T.imageId(sets{1}(1)));
        if i == 3
            label = label + " → " + r0.predTest(testIdx == k(j));
        end
        title(ax, label, FontSize=7);
        if j == 1
            ylabel(ax, rowName(i), FontSize=8);
            ax.YLabel.Visible = "on";
        end
    end
end
title(tl, sprintf("Class 9, track %d: EO frames, image ID from the first training frame (test: → predicted class)", trk), FontSize=10);
hw5_save_figure(fig, "q1_class9.png");

%% SAR started from the EO network
rt = getRun("q1_sar_from_eo_s0");
transfer.acc = rt.accTest;
transfer.accVal = rt.accVal;
transfer.history = rt.model.history;
[transfer.p, transfer.onlyScratch, transfer.onlyTransfer] = hw5_mcnemar(pred{2, 1}, rt.predTest, yTest);
fprintf("SAR from the EO network: test %.1f%% (validation %.1f%%), from scratch %.1f%% (%.1f%%); McNemar %d/%d p = %.3g\n", ...
    100 * transfer.acc, 100 * transfer.accVal, 100 * acc(2, 1), 100 * accVal(2, 1), ...
    transfer.onlyScratch, transfer.onlyTransfer, transfer.p);

fig = figure(Name="Q1 transfer", Position=[60 60 600 380]);
ax = axes(fig);
hs = main(2).history;
plot(ax, [0; hs.epoch], 100 * [main(2).initialVal(2); hs.valAcc], "o-", MarkerSize=3);
hold(ax, "on");
plot(ax, [0; transfer.history.epoch], 100 * [rt.model.initialVal(2); transfer.history.valAcc], "s-", MarkerSize=3);
hold(ax, "off");
xlabel(ax, "epoch"); ylabel(ax, "validation accuracy (%)");
legend(ax, ["SAR from scratch" "SAR from the EO network"], Location="southeast");
title(ax, "SAR alone, started from scratch or from the EO weights");
grid(ax, "on");
hw5_save_figure(fig, "q1_transfer.png");

save("hw5_q1_results.mat", "acc", "accVal", "bestEpoch", "mods", "ensAcc", "main", "mc", "nat", "track", "prior", ...
    "shared", "gap", "purge", "transfer", "params", "layerNames");

function y = iArgmax(p)
[~, y] = max(p, [], 2);
y = y - 1;
end

function q = iHolm(p)
% Holm step-down adjusted p-values.
[ps, order] = sort(p(:));
m = numel(ps);
adj = min(1, cummax((m - (1:m)' + 1) .* ps));
q = zeros(m, 1);
q(order) = adj;
end

function s = iThousands(n)
s = regexprep(sprintf("%d", n), "(\d)(?=(\d{3})+$)", "$1,");
end
