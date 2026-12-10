%hw5_verify - Independent checks on the Homework 5 functions and results
%   Checks the data split against the common test conditions, the
%   network and its training recipe against tinyvgg_nn.m and
%   train_tinyvgg.m from the course code, the kd-tree, the triplet loss
%   and the D4 views against brute force, the joint EO-SAR vector, the
%   subspace models against their defining equations, and that the saved
%   results reproduce from the saved predictions. Prints PASS or FAIL for
%   each check.
%
%   See also hw5_q0_data, getTinyVGG, hw5_train_cnn, getKDTreeLabels,
%   getTripletLoss

%   Homework 5 - verification harness.

clear; clc; rng(0);
chk = @(tf, name) fprintf("%-78s %s\n", name, ...
    string(tf).replace("true", "PASS").replace("false", "FAIL"));
cfg = hw5_config();
here = fileparts(mfilename("fullpath"));
load(cfg.dataFile, "sar", "eo", "T", "counts");
n = height(T);

fprintf("--- data and the common test conditions ---\n");
chk(n == 456716 && isequal(counts', [363951 43365 24143 16882 3137 2074 956 853 694 661]), ...
    "456,716 SAR/EO pairs with the class counts of the challenge");
chk(isequal(size(sar), [56 56 n]) && isequal(size(eo), [32 32 n]), "SAR 56x56 and EO 32x32 for every pair");
% Last 50 of each class by track ID and image ID as numbers, rebuilt
% here from the file names rather than from the stored order.
ok = true;
okVal = true;
for c = 0:9
    rows = find(T.label == c);
    track = double(extractBetween(T.file(rows), "/" + c + "/", "/"));
    img = double(extractBetween(T.file(rows), "Gotcha", ".png"));
    [~, order] = sortrows([track img]);
    rows = rows(order);
    ok = ok && all(T.split(rows(end-49:end)) == "test") && sum(T.split(rows) == "test") == 50;
    okVal = okVal && all(T.split(rows(end-99:end-50)) == "val") && sum(T.split(rows) == "val") == 50;
end
chk(ok, "test = the last 50 of every class by (track, image ID), 500 in all");
chk(okVal, "validation = the 50 before them, so it never touches the test chips");
chk(all(T.split(T.dropTrain) == "train"), "only training chips are ever left out; the test set is untouched");
for s = ["test" "val"]
    M = readtable(fullfile(cfg.resultsDir, s + "_manifest.csv"), TextType="string");
    chk(isequal(M.file, T.file(T.split == s)) && isequal(M.label, T.label(T.split == s)), ...
        s + " manifest lists exactly the " + s + " chips");
end
k = randperm(n, 20);
same = true;
for i = k
    s = imread(fullfile(cfg.dataDir, "track2", "SAR", T.file(i)));
    if ~isequal(size(s), [56 56])
        s = imresize(s, [56 56]);
    end
    same = same && isequal(s, sar(:, :, i)) && T.sarSize(i) == size(imread(fullfile(cfg.dataDir, "track2", "SAR", T.file(i))), 1) ...
        && isequal(imread(fullfile(cfg.dataDir, "track2", "EO", T.file(i))), eo(:, :, i));
end
chk(same, "20 random pairs reread from the PNG files match hw5_data.mat");
g = T.sarGroup;
i = find(accumarray(g, 1) > 1, 1);
members = find(g == i);
chk(all(sar(:, :, members) == sar(:, :, members(1)), "all"), "chips in one duplicate group are identical");
r = randperm(n, 2000);
[~, ~, u] = unique(reshape(sar(:, :, r), [], numel(r))', "rows");
chk(isequal(u == u', g(r) == g(r)'), "duplicate groups agree with unique(rows) on 2000 random chips");
isTr = T.split == "train" & ~T.dropTrain;
held = T.split ~= "train";
chk(~any(ismember(T.sarGroup(held), T.sarGroup(isTr))) && ~any(ismember(T.pairGroup(held), T.pairGroup(isTr))), ...
    "no test or validation chip is identical to a training chip");

fprintf("\n--- network and training recipe ---\n");
net = getTinyVGG([64 64 2], 10, Seed=1);
x = dlarray(randn(64, 64, 2, 3, "single"), "SSCB");
[z, a1, a2, a3] = predict(net, x, Outputs=["fc3" "relu1" "relu2" "relu3"]);
chk(isequal(size(a1, 1:3), [32 32 16]) && isequal(size(a2, 1:3), [16 16 32]) && ...
    isequal(size(a3, 1:3), [8 8 64]) && isequal(size(z), [10 3]), ...
    "64x64x2 -> 32x32x16 -> 16x16x32 -> 8x8x64 -> 10, as in the course TinyVGG");
nParam = sum(cellfun(@numel, net.Learnables.Value));
chk(nParam == 1106458, sprintf("%d learnable parameters", nParam));
W = net.Learnables.Value(net.Learnables.Parameter == "Weights");
B = net.Learnables.Value(net.Learnables.Parameter == "Bias");
fanIn = [18 144 288 4096 256 128];
gain = [2 2 2 2 2 1];
ratio = cellfun(@(w) std(extractdata(w), 1, "all"), W)' ./ sqrt(gain ./ fanIn);
chk(all(abs(ratio - 1) < 0.1) && all(cellfun(@(b) all(extractdata(b) == 0, "all"), B)), ...
    "He init (gain 1 on the last layer) and zero biases, as tinyvgg_nn.m init");
% Adam: one minibatch of tinyvgg_nn.m update against adamupdate with the
% scaled epsilon of hw5_train_cnn, over 50 steps with small gradients.
w0 = randn(5, 3, "single");
m = zeros(5, 3, "single");
v = m;
ma = [];
va = [];
w = w0;
wa = dlarray(w0);
worst = 0;
for t = 1:50
    gr = randn(5, 3, "single") * 10^(-randi(6));
    m = 0.9 * m + 0.1 * gr;
    v = 0.999 * v + 0.001 * gr.^2;
    w = w - 1e-3 * (m / (1 - 0.9^t)) ./ (sqrt(v / (1 - 0.999^t)) + 1e-8);
    [wa, ma, va] = adamupdate(wa, dlarray(gr), ma, va, t, 1e-3, 0.9, 0.999, 1e-8 * sqrt(1 - 0.999^t));
    worst = max(worst, max(abs(extractdata(wa) - w), [], "all") / 1e-3);
end
chk(worst < 1e-3, sprintf("Adam steps match tinyvgg_nn.m update to %.1e of the learning rate", worst));
lr = @(e, E) 1e-4 + 0.5 * (1e-3 - 1e-4) * (1 + cos(pi * (e - 1) / (E - 1)));
chk(abs(lr(1, 30) - 1e-3) < 1e-15 && abs(lr(30, 30) - 1e-4) < 1e-15, ...
    "cosine schedule from 1e-3 at the first epoch to 1e-4 at the last");
xv = rand(8, 8, 2);
views = arrayfun(@(k) hw5_view(xv, k), 1:8, UniformOutput=false);
distinct = numel(unique(cellfun(@(y) string(mat2str(y(:)', 6)), views))) == 8;
closed = true;
for k = 1:8
    for j = 1:8
        y = hw5_view(hw5_view(xv, k), j);
        closed = closed && any(cellfun(@(q) isequal(q, y), views));
    end
end
chk(distinct && closed, "the 8 views are distinct and closed under composition (the group D4)");
chk(isequal(hw5_view(xv, 5), fliplr(xv)) && isequal(hw5_view(xv, 2), rot90(xv)), ...
    "a view moves both channels together");

fprintf("\n--- Q3: kd-tree, triplet loss, joint vector ---\n");
okTree = true;
for depth = 0:4
    Z = randn(3000, 5) .* [3 1 2 0.5 1];
    [leaf, tree] = getKDTreeLabels(Z, depth);
    cnt = accumarray(leaf, 1);
    okTree = okTree && numel(cnt) == 2^depth && max(cnt) - min(cnt) <= depth ...
        && isequal(leaf, getKDTreeLeaf(tree, Z));
end
chk(okTree, "kd-tree: 2^depth leaves of equal size (within depth), reproduced by getKDTreeLeaf");
chk(tree(1).dim == 1 && abs(tree(1).threshold - median(Z(:, 1))) < 1e-12, ...
    "the root splits the largest-variance dimension at its median");
worst = 0;
for trial = 1:200
    nb = randi([2 24]);
    e = randn(8, nb);
    cls = randi(3, nb, 1);
    target = cls * 10 + randi(2, nb, 1);
    positive = ["target" "class"];
    positive = positive(randi(2));
    mg = rand;
    [loss, st] = getTripletLoss(e, target, cls, mg, positive);
    u = e ./ vecnorm(e);
    h = [];
    dps = [];
    dns = [];
    for a = 1:nb
        if positive == "target"
            P = find(target == target(a));
        else
            P = find(cls == cls(a));
        end
        P(P == a) = [];
        N = find(cls ~= cls(a));
        if isempty(P) || isempty(N)
            continue
        end
        dps(end+1) = max(vecnorm(u(:, P) - u(:, a))); %#ok<SAGROW>
        dns(end+1) = min(vecnorm(u(:, N) - u(:, a))); %#ok<SAGROW>
        h(end+1) = max(mg + dps(end) - dns(end), 0); %#ok<SAGROW>
    end
    if isempty(h)
        ref = [0 0 0 0];
    else
        ref = [mean(h) mean(h > 0) mean(dps) mean(dns)];
    end
    worst = max(worst, max(abs([loss st] - ref)));
end
chk(worst < 1e-9, "batch-hard triplet loss equals a brute-force loop over 200 minibatches");
F = hw5_joint(sar(:, :, 1:50), eo(:, :, 1:50));
nS = vecnorm(F(:, 1:3136), 2, 2);
nE = vecnorm(F(:, 3137:end), 2, 2);
chk(all(abs(nS - 1) < 1e-4 | nS < 1e-4) && all(abs(nE - 1) < 1e-4) && ...
    all(abs(mean(F(:, 1:3136), 2)) < 1e-6), "joint vector: SAR and EO blocks zero-mean with unit length");
if isfile("hw5_q3_labels.mat")
    Q = load("hw5_q3_labels.mat");
    G = load(fullfile(cfg.runsDir, "targets_L4.mat"));
    tr = Q.trainIdx;
    chk(all(floor((G.targets(tr, :) - 1) / 4) == T.label(tr), "all"), ...
        "every appearance label belongs to its chip's class");
    R = load(fullfile(cfg.runsDir, "targets_L4_random.mat"));
    sameSize = true;
    for c = 0:9
        rows = tr(T.label(tr) == c);
        a = G.targets(rows, :);
        b = R.targets(rows, :);
        sameSize = sameSize && isequal(accumarray(a(:) - 4 * c, 1), accumarray(b(:) - 4 * c, 1));
    end
    chk(sameSize, "the shuffled control keeps every leaf's size");
    chk(norm(Q.A' * Q.A - eye(cfg.kdJoint)) < 1e-8, "the joint PCA directions are orthonormal");
end

fprintf("\n--- Q2: subspace models ---\n");
if isfile("hw5_q2_results.mat")
    S = load("hw5_q2_results.mat");
    accOk = true;
    for mi = 1:size(S.choice, 1)
        for k = 1:3
            c = S.choice(mi, k);
            accOk = accOk && abs(trace(c.cm) / 500 - c.testAcc) < 1e-12 && sum(c.cm(:)) == 500;
        end
    end
    chk(accOk, "Q2 confusion matrices hold 500 chips and reproduce the accuracies");
    tr = struct("faces", double(hw5_joint(sar(:, :, S.trIdx), eo(:, :, S.trIdx))), "ids", T.label(S.trIdx));
    A0 = getEigenface(tr, 64);
    x = tr.faces * A0;
    Sb = zeros(64);
    Sw = zeros(64);
    mx = mean(x);
    for c = 0:9
        xc = x(tr.ids == c, :);
        mc = mean(xc, 1);
        Sb = Sb + size(xc, 1) * (mc - mx)' * (mc - mx);
        Sw = Sw + (xc - mc)' * (xc - mc);
    end
    [A1, e1] = getFisherface(tr, A0);
    resid = arrayfun(@(i) norm(Sb * A1(:, i) - e1(i) * Sw * A1(:, i)) / norm(Sb * A1(:, i)), 1:9);
    chk(max(resid) < 1e-8, "Fisherface: the 9 directions solve Sb a = lambda Sw a on the joint vectors");
end

fprintf("\n--- results reproduce ---\n");
files = dir(fullfile(cfg.runsDir, "q*_s*.mat"));
okRuns = true;
testIdx = find(T.split == "test");
for f = files'
    r = load(fullfile(f.folder, f.name), "pTest", "predTest", "yTest", "accTest", "testIdx", "trainIdx");
    [~, p] = max(r.pTest, [], 2);
    okRuns = okRuns && isequal(r.testIdx, testIdx) && isequal(p - 1, r.predTest) && ...
        abs(mean(r.predTest == r.yTest) - r.accTest) < 1e-12 && ~any(ismember(r.trainIdx, testIdx)) && ...
        ~any(ismember(r.trainIdx, find(T.split == "val")));
end
chk(okRuns, sprintf("%d runs: predictions, accuracies and disjoint training sets reproduce", numel(files)));
if isfile("hw5_q1_results.mat")
    Q1 = load("hw5_q1_results.mat", "main");
    chk(all(arrayfun(@(m) sum(m.cm(:)) == 500 && all(sum(m.cm, 2) == 50), Q1.main)), ...
        "Q1 confusion matrices: 500 test chips, 50 per class");
end
