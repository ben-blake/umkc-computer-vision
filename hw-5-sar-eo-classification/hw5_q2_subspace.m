%hw5_q2_subspace - Baseline 2, Eigenface, Fisherface and Laplacianface
%   Trains the three subspace models of Homework 4 on a class-balanced
%   sample of the training chips, cfg.q2PerClass of every class, for the
%   SAR chips, the EO chips and the joint EO-SAR vectors of hw5_joint.
%   A chip is classified by its nearest training chip (1-NN) or by the
%   nearest class mean in the model's space. The Eigenface dimension d0,
%   the Laplacianface dimension d2 and the classifier are chosen on the
%   validation chips; the test chips are classified once, with the chosen
%   settings, for the confusion matrices and error rates. A last run
%   trains Fisherface on up to cfg.q2Large chips per class to see what
%   more data is worth.
%
%   See also getEigenface, getFisherface, getLaplacianface, hw5_joint

%   Homework 5, Q2.

clear; clc;
cfg = hw5_config();
load(cfg.dataFile, "sar", "eo", "T");
isTrain = T.split == "train" & ~T.dropTrain;
valIdx = find(T.split == "val");
testIdx = find(T.split == "test");

% The balanced training sample.
rng(cfg.seed);
trIdx = zeros(0, 1);
for c = 0:9
    pool = find(isTrain & T.label == c);
    trIdx = [trIdx; pool(randperm(numel(pool), cfg.q2PerClass))]; %#ok<AGROW>
end
fprintf("Q2 training sample: %d chips, %d per class\n", numel(trIdx), cfg.q2PerClass);

feat = @(idx) hw5_joint(sar(:, :, idx), eo(:, :, idx));
mods = ["SAR" "EO" "joint"];
cols = {1:3136, 3137:4160, 1:4160};
Ftr = double(feat(trIdx));
Fval = double(feat(valIdx));
Fte = double(feat(testIdx));
ytr = T.label(trIdx);
yval = T.label(valIdx);
yte = T.label(testIdx);

models = ["Eigenface" "Fisherface" "Laplacianface"];
classifiers = ["1-NN" "class mean"];
d0List = cfg.q2d0;
d2List = cfg.q2d2;
% val(m, d0, d2, model, classifier): validation accuracy; d2 only varies
% for Laplacianface, Eigenface uses all d0 directions and Fisherface 9.
val = nan(numel(mods), numel(d0List), numel(d2List), 3, 2);
for mi = 1:numel(mods)
    tr = struct("faces", Ftr(:, cols{mi}), "ids", ytr);
    [Afull, eig0] = getEigenface(tr, max(d0List));
    explained.(mods(mi)) = cumsum(eig0) / sum(eig0);
    for di = 1:numel(d0List)
        A0 = Afull(:, 1:d0List(di));
        A1 = getFisherface(tr, A0);
        A2all = getLaplacianface(tr, A0, Dim=d0List(di));
        P = {A0, A0 * A1};
        for k = 1:2
            [val(mi, di, :, k, 1), val(mi, di, :, k, 2)] = ...
                iAccuracy(Ftr(:, cols{mi}) * P{k}, ytr, Fval(:, cols{mi}) * P{k}, yval);
        end
        for ki = 1:numel(d2List)
            if d2List(ki) > d0List(di)
                continue
            end
            P2 = A0 * A2all(:, 1:d2List(ki));
            [val(mi, di, ki, 3, 1), val(mi, di, ki, 3, 2)] = ...
                iAccuracy(Ftr(:, cols{mi}) * P2, ytr, Fval(:, cols{mi}) * P2, yval);
        end
        fprintf("%-5s d0 = %3d | validation 1-NN: E %.3f F %.3f L %.3f | class mean: E %.3f F %.3f L %.3f\n", ...
            mods(mi), d0List(di), val(mi, di, 1, 1, 1), val(mi, di, 1, 2, 1), max(val(mi, di, :, 3, 1)), ...
            val(mi, di, 1, 1, 2), val(mi, di, 1, 2, 2), max(val(mi, di, :, 3, 2)));
    end
end

% The chosen setting of every modality and model, by validation accuracy,
% the smaller d0 and d2 winning a tie, then the test chips once.
choice = struct([]);
for mi = 1:numel(mods)
    tr = struct("faces", Ftr(:, cols{mi}), "ids", ytr);
    for k = 1:3
        v = squeeze(val(mi, :, :, k, :));       % d0 x d2 x classifier
        if k < 3
            v(:, 2:end, :) = NaN;               % d2 does not apply
        end
        [best, at] = max(v(:));
        [di, ki, ci] = ind2sub(size(v), at);
        d0 = d0List(di);
        A0 = getEigenface(tr, d0);
        switch k
            case 1
                P = A0;
                d = d0;
            case 2
                P = A0 * getFisherface(tr, A0);
                d = size(P, 2);
            case 3
                A2 = getLaplacianface(tr, A0, Dim=d2List(ki));
                P = A0 * A2;
                d = d2List(ki);
        end
        pred = iPredict(Ftr(:, cols{mi}) * P, ytr, Fte(:, cols{mi}) * P, ci);
        cm = confusionmat(yte, pred, Order=0:9);
        acc = sum(diag(cm)) / sum(cm(:));
        choice(mi, k).modality = mods(mi);
        choice(mi, k).model = models(k);
        choice(mi, k).d0 = d0;
        choice(mi, k).d = d;
        choice(mi, k).classifier = classifiers(ci);
        choice(mi, k).valAcc = best;
        choice(mi, k).testAcc = acc;
        choice(mi, k).pred = pred;
        choice(mi, k).cm = cm;
        choice(mi, k).P = P;
        fprintf("%-5s %-13s d0 = %3d, d = %3d, %-10s validation %.3f, test %.3f (error %.1f%%)\n", ...
            mods(mi), models(k), d0, d, classifiers(ci), best, acc, 100 * (1 - acc));
    end
end

% Significance on the test chips, joint vectors: each pair of models, and
% each modality under Fisherface.
mc = struct([]);
pairs = {[3 1 3 2], [3 1 3 3], [3 2 3 3], [1 2 2 2], [1 2 3 2], [2 2 3 2]};
for q = 1:numel(pairs)
    a = pairs{q}(1:2);
    b = pairs{q}(3:4);
    [p, oa, ob] = hw5_mcnemar(choice(a(1), a(2)).pred, choice(b(1), b(2)).pred, yte);
    mc(q).a = mods(a(1)) + " " + models(a(2));
    mc(q).b = mods(b(1)) + " " + models(b(2));
    mc(q).onlyA = oa;
    mc(q).onlyB = ob;
    mc(q).p = p;
    fprintf("%-22s vs %-22s %3d / %3d, p = %.3g\n", mc(q).a, mc(q).b, oa, ob, p);
end

% More data for Fisherface: up to cfg.q2Large chips per class, with the
% chosen joint d0. The class mean classifier keeps the larger classes
% from winning by number.
predBig = cell(1, 2);
accBig = zeros(1, 2);
bigIdx = zeros(0, 1);
for c = 0:9
    pool = find(isTrain & T.label == c);
    bigIdx = [bigIdx; pool(randperm(numel(pool), min(cfg.q2Large, numel(pool))))]; %#ok<AGROW>
end
Fbig = double(feat(bigIdx));
ybig = T.label(bigIdx);
trBig = struct("faces", Fbig, "ids", ybig);
d0 = choice(3, 2).d0;
A0 = getEigenface(trBig, d0);
Pbig = A0 * getFisherface(trBig, A0);
for ci = 1:2
    predBig{ci} = iPredict(Fbig * Pbig, ybig, Fte * Pbig, ci);
    accBig(ci) = mean(predBig{ci} == yte);
end
fprintf("joint Fisherface on %d chips (up to %d per class), d0 = %d: test 1-NN %.3f, class mean %.3f\n", ...
    numel(bigIdx), cfg.q2Large, d0, accBig(1), accBig(2));

save("hw5_q2_results.mat", "val", "d0List", "d2List", "mods", "models", "classifiers", ...
    "choice", "mc", "explained", "trIdx", "accBig", "predBig", "bigIdx");

% Confusion matrices of the chosen joint models.
fig = figure(Name="Q2 confusion", Position=[60 60 1500 500]);
tl = tiledlayout(fig, 1, 3, TileSpacing="compact", Padding="compact");
for k = 1:3
    hw5_plot_confusion(nexttile(tl), choice(3, k).cm, cfg.classNames, ...
        sprintf("%s, d0 = %d, d = %d, %s\naccuracy %.1f%%, error %.1f%%", models(k), ...
        choice(3, k).d0, choice(3, k).d, choice(3, k).classifier, ...
        100 * choice(3, k).testAcc, 100 * (1 - choice(3, k).testAcc)));
end
title(tl, "Q2: joint EO-SAR subspace models, 500 test chips");
hw5_save_figure(fig, "q2_confusion.png");

% The first basis images of the joint models: SAR half above, EO below.
fig = figure(Name="Q2 basis", Position=[60 60 1100 330]);
tl = tiledlayout(fig, 3, 6, TileSpacing="tight", Padding="compact");
for k = 1:3
    for j = 1:6
        ax = nexttile(tl);
        b = choice(3, k).P(:, j);
        imagesc(ax, [rescale(reshape(b(1:3136), 56, 56)), ...
            rescale(imresize(reshape(b(3137:end), 32, 32), [56 56], "nearest"))]);
        colormap(ax, "gray"); axis(ax, "image", "off");
        if j == 1
            ylabel(ax, models(k));
            ax.YLabel.Visible = "on";
        end
        title(ax, sprintf("%s %d", extractBefore(models(k), 2), j), FontSize=8);
    end
end
title(tl, "Q2: first six basis vectors of each joint model, SAR (left) and EO (right)");
hw5_save_figure(fig, "q2_basis.png");

function [acc1, acc2] = iAccuracy(Xtr, ytr, Xq, yq)
acc1 = mean(iPredict(Xtr, ytr, Xq, 1) == yq);
acc2 = mean(iPredict(Xtr, ytr, Xq, 2) == yq);
end

function pred = iPredict(Xtr, ytr, Xq, classifier)
% 1: label of the nearest training chip. 2: the nearest class mean.
if classifier == 1
    [~, nn] = min(pdist2(Xq, Xtr), [], 2);
    pred = ytr(nn);
else
    [g, cls] = findgroups(ytr);
    M = splitapply(@(x) mean(x, 1), Xtr, g);
    [~, nn] = min(pdist2(Xq, M), [], 2);
    pred = cls(nn);
end
end
