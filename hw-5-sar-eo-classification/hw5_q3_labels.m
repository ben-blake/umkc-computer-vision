%hw5_q3_labels - Appearance labels from a PCA of the joint EO-SAR vectors
%   Fits a PCA, kd = cfg.kdJoint, to the joint EO-SAR vectors of
%   hw5_joint over a class-balanced sample of the training chips in all
%   8 views of hw5_view, projects every view of every training chip, and
%   partitions each class with a kd-tree of depth log2(L) for L = 2, 4
%   and 8 leaves. The new ground truth of view v of chip i is the pair
%   (class, leaf), numbered class*L + leaf. Labels are given per view
%   because a flipped or rotated chip lands in a different part of the
%   PCA space than the chip itself. As a control, the L = 4 leaves are
%   also shuffled within each class, which keeps their sizes and removes
%   their meaning. The labels go to runs/targets_*.mat for hw5_run, and
%   the figures show the spectrum, the leaves and how many tracks each
%   leaf mixes.
%
%   See also hw5_joint, getKDTreeLabels, hw5_q3_triplet

%   Homework 5, Q3 - appearance labels.

clear; clc;
cfg = hw5_config();
load(cfg.dataFile, "sar", "eo", "T");
trainIdx = find(T.split == "train" & ~T.dropTrain);
nTr = numel(trainIdx);
y = T.label(trainIdx);

% PCA on a class-balanced sample, in all 8 views, so that the principal
% directions do not depend on which way a vehicle happens to face. The
% covariance is accumulated a block at a time in double precision.
rng(cfg.seed);
sample = zeros(0, 1);
for c = 0:9
    pool = trainIdx(T.label(trainIdx) == c);
    sample = [sample; pool(randperm(numel(pool), min(cfg.pcaPerClass, numel(pool))))]; %#ok<AGROW>
end
p = 56^2 + 32^2;
s1 = zeros(1, p);
s2 = zeros(p);
m = 0;
for v = 1:8
    F = double(hw5_joint(hw5_view(sar(:, :, sample), v), hw5_view(eo(:, :, sample), v)));
    s1 = s1 + sum(F, 1);
    s2 = s2 + F' * F;
    m = m + size(F, 1);
end
mu = s1 / m;
C = (s2 - m * (mu' * mu)) / (m - 1);
C = (C + C') / 2;
[V, lambda] = eig(C, "vector");
[lambda, order] = sort(lambda, "descend");
A = V(:, order(1:cfg.kdJoint));
explained = cumsum(lambda) / sum(lambda);
fprintf("PCA on %d chips x 8 views: %d directions keep %.1f%% of the variance\n", ...
    numel(sample), cfg.kdJoint, 100 * explained(cfg.kdJoint));

% Every view of every training chip in the kd-dimensional space.
Z = zeros(nTr, cfg.kdJoint, 8, "single");
for v = 1:8
    for s = 1:20000:nTr
        k = s:min(s + 19999, nTr);
        F = hw5_joint(hw5_view(sar(:, :, trainIdx(k)), v), hw5_view(eo(:, :, trainIdx(k)), v));
        Z(k, :, v) = (double(F) - mu) * A;
    end
end

% A kd-tree per class over all views of its chips.
leaves = cfg.leafList;
leafOf = cell(numel(leaves), 1);                % nTr-by-8 leaf per view
trees = cell(numel(leaves), 10);
for li = 1:numel(leaves)
    leafOf{li} = zeros(nTr, 8);
    for c = 0:9
        rows = find(y == c);
        Zc = reshape(permute(Z(rows, :, :), [1 3 2]), [], cfg.kdJoint);   % view-major rows
        [lf, trees{li, c+1}] = getKDTreeLabels(double(Zc), log2(leaves(li)));
        leafOf{li}(rows, :) = reshape(lf, numel(rows), 8);
    end
end

if ~isfolder(cfg.runsDir)
    mkdir(cfg.runsDir);
end
n = height(T);
for li = 1:numel(leaves)
    L = leaves(li);
    targets = repmat(T.label * L + 1, 1, 8);
    targets(trainIdx, :) = y * L + leafOf{li};
    save(fullfile(cfg.runsDir, sprintf("targets_L%d.mat", L)), "targets", "L");
end
% The control: the L = 4 labels shuffled within each class.
li = find(leaves == 4);
shuffled = leafOf{li};
rng(cfg.seed + 1);
for c = 0:9
    rows = find(y == c);
    v = shuffled(rows, :);
    shuffled(rows, :) = reshape(v(randperm(numel(v))), size(v));
end
targets = repmat(T.label * 4 + 1, 1, 8);
targets(trainIdx, :) = y * 4 + shuffled;
L = 4;
save(fullfile(cfg.runsDir, "targets_L4_random.mat"), "targets", "L");

% How the leaves look. For every leaf: its size, its number of tracks, and
% the share of its chip views that come from its most common track.
stats = cell(numel(leaves), 1);
for li = 1:numel(leaves)
    L = leaves(li);
    S = zeros(10 * L, 5);                       % class, leaf, views, tracks, top track share
    for c = 0:9
        rows = find(y == c);
        tr = repmat(T.track(trainIdx(rows)), 1, 8);
        lf = leafOf{li}(rows, :);
        for l = 1:L
            t = tr(lf == l);
            [~, ~, g] = unique(t);
            S(c * L + l, :) = [c l numel(t) max(g) max(accumarray(g, 1)) / numel(t)];
        end
    end
    stats{li} = S;
    fprintf("L = %d: leaf sizes %d to %d views; median %.0f tracks per leaf in class 0\n", ...
        L, min(S(:, 3)), max(S(:, 3)), median(S(S(:, 1) == 0, 4)));
end

% The same view in the leaf of the chip itself and of its 7 other views:
% how often does flipping or rotating a chip move it to another leaf?
li = find(leaves == 4);
moved = mean(leafOf{li}(:, 2:8) ~= leafOf{li}(:, 1), "all");
fprintf("L = 4: a flip or rotation changes the leaf of %.1f%% of the chips\n", 100 * moved);

save("hw5_q3_labels.mat", "A", "mu", "lambda", "explained", "leaves", "leafOf", "trees", ...
    "stats", "moved", "sample", "trainIdx");

% Figure: spectrum and the mean chip of every leaf, L = 4, view as drawn.
fig = figure(Name="Q3 spectrum", Position=[60 60 560 380]);
ax = axes(fig);
plot(ax, 1:64, 100 * explained(1:64), "-o", MarkerSize=3);
xline(ax, cfg.kdJoint, ":", sprintf("kd = %d, %.1f%%", cfg.kdJoint, 100 * explained(cfg.kdJoint)));
xlabel(ax, "principal directions"); ylabel(ax, "variance kept (%)");
title(ax, "Joint EO-SAR PCA, 8 views of a class-balanced sample");
grid(ax, "on");
hw5_save_figure(fig, "q3_spectrum.png");

L = 4;
fig = figure(Name="Q3 leaves", Position=[40 40 1300 560]);
tl = tiledlayout(fig, 2 * L, 10, TileSpacing="tight", Padding="compact");
for l = 1:L
    for modality = ["SAR" "EO"]
        for c = 0:9
            rows = find(y == c);
            [r, v] = find(leafOf{li}(rows, :) == l);
            k = randperm(numel(r), min(400, numel(r)));
            pick = r(k);
            vv = v(k);
            if modality == "SAR"
                src = sar;
            else
                src = eo;
            end
            acc = 0;
            for k = 1:numel(pick)
                acc = acc + double(hw5_view(src(:, :, trainIdx(rows(pick(k)))), vv(k)));
            end
            ax = nexttile(tl);
            imagesc(ax, acc / numel(pick));
            colormap(ax, "gray"); axis(ax, "image", "off");
            if l == 1 && modality == "SAR"
                title(ax, cfg.classNames(c + 1), FontSize=8);
            end
            if c == 0
                text(ax, -2, size(acc, 1) / 2, sprintf("leaf %d %s", l, modality), ...
                    HorizontalAlignment="right", FontSize=8);
            end
        end
    end
end
title(tl, "Q3: mean chip of each appearance leaf, L = 4 (up to 400 chip views each)");
hw5_save_figure(fig, "q3_leaves.png");
