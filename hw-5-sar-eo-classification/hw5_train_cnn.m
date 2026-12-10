function model = hw5_train_cnn(D, trainIdx, valIdx, opts)
%hw5_train_cnn - Train TinyVGG on SAR/EO chips the way tinyvgg does
%   model = hw5_train_cnn(D, trainIdx, valIdx) trains the network of
%   getTinyVGG on the chips trainIdx of D with softmax cross-entropy,
%   following the recipe of train_tinyvgg.m: Adam with beta1 = 0.9,
%   beta2 = 0.999 and epsilon = 1e-8, a cosine learning rate from 1e-3
%   in the first epoch to 1e-4 in the last, weight decay 1e-4 on the
%   weights but not the biases, the global gradient norm clipped at 5,
%   minibatches of 64, the mean and standard deviation of each channel
%   taken from the training chips only, and a random flip and rotation
%   by a multiple of 90 degrees of every training chip, the same for all
%   of its channels. After every epoch the network is measured on the
%   chips valIdx, and the epoch with the best validation accuracy, the
%   lower validation cross-entropy breaking a tie, is kept.
%
%   D is a structure with the 56-by-56-by-N SAR chips in sar, the
%   32-by-32-by-N EO chips in eo and their classes 0 to 9 in label. The
%   chips are resized to 64 by 64 a minibatch at a time. model holds the
%   kept network, the network after the last epoch, the normalization
%   and the training history.
%
%   model = hw5_train_cnn(___, Name=Value) sets:
%
%     Modality      - "both" for SAR and EO as two channels, "sar" or "eo"
%     Epochs        - number of epochs, 30; the learning rate schedule
%                     spans exactly this many
%     Sampling      - "balanced" draws DrawsPerClass chips of every class
%                     per epoch, "track" draws DrawsPerClass times a track
%                     of the class and then a chip of that track, so every
%                     vehicle of a class counts the same however many
%                     frames it has (D.track is then required), "natural"
%                     draws 10*DrawsPerClass chips from all training chips
%                     alike, and "pk" builds every
%                     minibatch from PK(1) classes, two targets of each
%                     class and PK(2) chips of each target
%     DrawsPerClass - chips per class per epoch, 2000, so an epoch is
%                     20,000 chips whatever the sampling
%     Targets       - N-by-1 or N-by-8 training targets 1 to T when the
%                     network is trained on finer labels than the 10
%                     classes. Column v is the target of view v of the
%                     chip, see hw5_view. Every target belongs to one class.
%     TripletWeight - weight of the batch-hard triplet loss on the
%                     L2-normalized fc2 output, 0 for none. It rises
%                     linearly from 0 over the first two epochs.
%     TripletPositive - "target": a positive has the anchor's target, and
%                     chips of the same class but another target are
%                     neither positive nor negative; "class": a positive
%                     has the anchor's class. Negatives always have
%                     another class.
%     Margin        - triplet margin, 0.2
%     PK            - [classes per batch, chips per target], [8 4]
%     InitialNet    - a dlnetwork to start from instead of a new one
%     Seed          - seed of the initialization and of the sampling
%     Verbose       - print one line per epoch, true
%
%   See also getTinyVGG, getTripletLoss, hw5_predict_cnn, hw5_view, hw5_q1_cnn

%   Homework 5 - TinyVGG training loop.

arguments
    D (1,1) struct
    trainIdx (:,1) double
    valIdx (:,1) double
    opts.Modality (1,1) string {mustBeMember(opts.Modality, ["sar" "eo" "both"])} = "both"
    opts.Epochs (1,1) double {mustBeInteger, mustBePositive} = 30
    opts.Sampling (1,1) string {mustBeMember(opts.Sampling, ["balanced" "track" "natural" "pk"])} = "balanced"
    opts.DrawsPerClass (1,1) double {mustBeInteger, mustBePositive} = 2000
    opts.Targets double = []
    opts.TripletWeight (1,1) double {mustBeNonnegative} = 0
    opts.TripletPositive (1,1) string {mustBeMember(opts.TripletPositive, ["target" "class"])} = "target"
    opts.Margin (1,1) double {mustBePositive} = 0.2
    opts.PK (1,2) double {mustBeInteger, mustBePositive} = [8 4]
    opts.BatchSize (1,1) double {mustBeInteger, mustBePositive} = 64
    opts.LearnRate (1,1) double {mustBePositive} = 1e-3
    opts.MinLearnRate (1,1) double {mustBePositive} = 1e-4
    opts.WeightDecay (1,1) double {mustBeNonnegative} = 1e-4
    opts.ClipNorm (1,1) double {mustBePositive} = 5
    opts.Augment (1,1) logical = true
    opts.InitialNet = []
    opts.Seed (1,1) double = 0
    opts.Verbose (1,1) logical = true
end

cfg = hw5_config();
labels = double(D.label(:));
nClass = 10;
nTr = numel(trainIdx);
if isempty(opts.Targets)
    targets = repmat(labels + 1, 1, 8);
else
    targets = opts.Targets;
    if size(targets, 2) == 1
        targets = repmat(targets, 1, 8);
    end
end
% Targets of every training chip and view, and the class of each target.
tv = targets(trainIdx, :);                     % nTr-by-8
nTarget = max(tv(:));
cv = repmat(labels(trainIdx) + 1, 1, 8);
classOf = accumarray(tv(:), cv(:), [nTarget 1], @(c) c(1));
nClassPerTarget = accumarray(tv(:), cv(:), [nTarget 1], @(c) numel(unique(c)));
assert(all(nClassPerTarget == 1), "hw5_train_cnn:target", ...
    "Every target must occur, and belong to a single class.");
toClass = single(full(sparse(1:nTarget, classOf, 1, nTarget, nClass)));   % T-by-10

inputs = @(idx) hw5_inputs(D.sar(:, :, idx), D.eo(:, :, idx), cfg.inputSize, opts.Modality);
norm = iNormalization(D, trainIdx, inputs);
Xval = inputs(valIdx);
if isempty(opts.InitialNet)
    net = getTinyVGG([cfg.inputSize size(Xval, 3)], nTarget, Seed=opts.Seed);
else
    net = opts.InitialNet;
end
rng(opts.Seed, "twister");

% Members of every target, as (chip, view) pairs, for the PK sampler.
[st, ord] = sort(tv(:));
first = accumarray(st, (1:numel(st))', [nTarget 1], @min);
last = accumarray(st, (1:numel(st))', [nTarget 1], @max);
if opts.Sampling == "track"
    trackOf = double(D.track(trainIdx));
else
    trackOf = zeros(nTr, 1);
end
S = struct("trainIdx", trainIdx, "nTr", nTr, "labels", labels(trainIdx), "track", trackOf, ...
    "ord", ord, "first", first, "last", last, "classOf", classOf);

isWeight = net.Learnables.Parameter == "Weights";
avgG = [];
avgSqG = [];
t = 0;
nEpoch = opts.Epochs;
names = ["epoch" "trainLoss" "trainCE" "trainAcc" "triplet" "active" "dPos" "dNeg" ...
    "gradNorm" "valCE" "valAcc" "learnRate" "seconds"];
history = array2table(zeros(0, numel(names)), VariableNames=names);
iterLoss = zeros(0, 1);
best = struct("acc", -Inf, "ce", Inf, "epoch", 0, "net", []);
v0 = iMeasure(net, Xval, labels(valIdx), norm, toClass);
if opts.Verbose
    fprintf("initial validation CE %.4f, accuracy %.2f%%\n", v0.ce, 100 * v0.acc);
end
timer = tic;
for epoch = 1:nEpoch
    progress = min((epoch - 1) / max(1, nEpoch - 1), 1);
    lr = opts.MinLearnRate + 0.5 * (opts.LearnRate - opts.MinLearnRate) * (1 + cos(pi * progress));
    [bChip, bView] = iBatches(opts, S);
    sums = zeros(1, 8);
    seen = 0;
    nBatch = numel(bChip);
    for b = 1:nBatch
        ids = bChip{b};
        views = bView{b};
        x = iBatch(inputs(ids), norm, views);
        tgt = targets(sub2ind(size(targets), ids, views));
        ramp = min(1, (epoch - 1 + b / nBatch) / 2);
        [loss, grad, stats] = dlfeval(@iLoss, net, x, tgt, labels(ids) + 1, nTarget, ...
            ramp * opts.TripletWeight, opts.Margin, opts.TripletPositive);
        % Weight decay as in tinyvgg_nn.m: lambda*W added to the weight
        % gradients only, then the global norm of all gradients clipped.
        grad.Value(isWeight) = cellfun(@(g, w) g + opts.WeightDecay * w, ...
            grad.Value(isWeight), net.Learnables.Value(isWeight), UniformOutput=false);
        gNorm = sqrt(sum(cellfun(@(g) sum(double(extractdata(g)).^2, "all"), grad.Value)));
        factor = min(1, opts.ClipNorm / max(gNorm, 1e-20));
        grad.Value = cellfun(@(g) g * factor, grad.Value, UniformOutput=false);
        % adamupdate divides by sqrt(v) + epsilon before the bias correction
        % of v, tinyvgg_nn.m after it, so epsilon is scaled to match.
        t = t + 1;
        [net, avgG, avgSqG] = adamupdate(net, grad, avgG, avgSqG, t, lr, 0.9, 0.999, ...
            1e-8 * sqrt(1 - 0.999^t));
        n = numel(ids);
        sums = sums + n * [loss stats gNorm];
        seen = seen + n;
        iterLoss(end+1, 1) = loss; %#ok<AGROW>
    end
    v = iMeasure(net, Xval, labels(valIdx), norm, toClass);
    history(end+1, :) = num2cell([epoch, sums / seen, v.ce, v.acc, lr, toc(timer)]); %#ok<AGROW>
    improved = v.acc > best.acc || (v.acc == best.acc && v.ce < best.ce);
    if improved
        best = struct("acc", v.acc, "ce", v.ce, "epoch", epoch, "net", net);
    end
    if opts.Verbose
        fprintf("epoch %2d | loss %.4f | CE %.4f / %.4f | accuracy %.2f%% / %.2f%% | lr %.3g | %.0f s%s\n", ...
            epoch, sums(1)/seen, sums(2)/seen, v.ce, 100 * sums(3)/seen, 100 * v.acc, lr, ...
            toc(timer), string(repmat(' [best]', 1, improved)));
    end
end

model = struct();
model.net = best.net;
model.netLast = net;
model.bestEpoch = best.epoch;
model.bestVal = [best.ce best.acc];
model.normalization = norm;
model.toClass = toClass;
model.modality = opts.Modality;
model.history = history;
model.iterLoss = iterLoss;
model.initialVal = [v0.ce v0.acc];
model.opts = rmfield(opts, ["Targets" "InitialNet"]);
end

function [loss, grad, stats] = iLoss(net, x, target, cls, nTarget, tripletWeight, margin, positive)
% Softmax cross-entropy over the targets, written out with log-sum-exp so
% it cannot overflow, plus the batch-hard triplet loss when it is on.
[z, e] = forward(net, x, Outputs=["fc3" "fc2"]);
n = numel(target);
T = full(sparse(target, 1:n, 1, nTarget, n));
zs = z - max(z, [], 1);
logp = zs - log(sum(exp(zs), 1));
ce = -sum(logp .* T, "all") / n;
[~, pred] = max(extractdata(z), [], 1);
acc = mean(pred(:) == target(:));
[trip, tstats] = getTripletLoss(e, target, cls, margin, positive);
loss = ce;
if tripletWeight > 0
    loss = loss + tripletWeight * trip;
end
grad = dlgradient(loss, net.Learnables);
loss = double(extractdata(loss));
stats = [double(extractdata(ce)) acc double(extractdata(trip)) tstats];
end

function v = iMeasure(net, X, y, norm, toClass)
% Cross-entropy and accuracy over the 10 classes. When the network is
% trained on finer targets, the probability of a class is the sum of the
% probabilities of its targets.
p = hw5_predict_cnn(struct("net", net, "normalization", norm, "toClass", toClass), X);
y = y(:) + 1;
v.ce = -mean(log(max(p(sub2ind(size(p), (1:numel(y))', y)), 1e-30)));
[~, pred] = max(p, [], 2);
v.acc = mean(pred == y);
end

function norm = iNormalization(D, trainIdx, inputs)
% Mean and standard deviation of every channel over the training chips at
% the network's input size, accumulated in blocks as
% tinyvgg_normalization.m does.
s1 = 0;
s2 = 0;
count = 0;
for s = 1:20000:numel(trainIdx)
    x = double(inputs(trainIdx(s:min(s + 19999, numel(trainIdx))))) / 255;
    s1 = s1 + sum(x, [1 2 4]);
    s2 = s2 + sum(x.^2, [1 2 4]);
    count = count + size(x, 1) * size(x, 2) * size(x, 4);
end
norm.mean = single(s1 / count);
norm.std = single(sqrt(max(s2 / count - (s1 / count).^2, 1e-6)));
end

function x = iBatch(X, norm, views)
x = single(X) / 255;
for k = 1:size(x, 4)
    if views(k) ~= 1
        x(:, :, :, k) = hw5_view(x(:, :, :, k), views(k));
    end
end
x = dlarray((x - norm.mean) ./ norm.std, "SSCB");
end

function [bChip, bView] = iBatches(opts, S)
% The minibatches of one epoch, as chip indices and views.
B = opts.BatchSize;
nDraw = 10 * opts.DrawsPerClass;
switch opts.Sampling
    case "natural"
        order = S.trainIdx(randi(S.nTr, nDraw, 1));
    case "track"
        order = zeros(0, 1);
        n = opts.DrawsPerClass;
        for c = 0:9
            inClass = find(S.labels == c);
            [~, ~, g] = unique(S.track(inClass));
            [~, byTrack] = sort(g);
            counts = accumarray(g, 1);
            starts = cumsum([1; counts(1:end-1)]);
            t = randi(numel(counts), n, 1);
            pick = inClass(byTrack(starts(t) + floor(rand(n, 1) .* counts(t))));
            order = [order; S.trainIdx(pick)]; %#ok<AGROW>
        end
        order = order(randperm(numel(order)));
    case "balanced"
        order = zeros(0, 1);
        for c = 0:9
            pool = S.trainIdx(S.labels == c);
            order = [order; iDraw(pool, opts.DrawsPerClass)]; %#ok<AGROW>
        end
        order = order(randperm(numel(order)));
    case "pk"
        % PK(1) different classes, two targets of each (one when the class
        % has a single target) and PK(2) chips of each target, so a batch
        % holds chips of one class that look alike, of one class that look
        % different, and of other classes.
        P = opts.PK(1);
        K = opts.PK(2);
        nBatch = round(nDraw / B);
        bChip = cell(nBatch, 1);
        bView = cell(nBatch, 1);
        for b = 1:nBatch
            members = zeros(0, 1);
            for c = randperm(10, P)
                ts = find(S.classOf == c);
                ts = ts(randperm(numel(ts), min(2, numel(ts))));
                for tg = ts'
                    pool = S.ord(S.first(tg):S.last(tg));
                    members = [members; iDraw(pool, K * (3 - numel(ts)))]; %#ok<AGROW>
                end
            end
            row = mod(members - 1, S.nTr) + 1;
            bChip{b} = S.trainIdx(row);
            bView{b} = floor((members - 1) / S.nTr) + 1;
        end
        return
end
if opts.Augment
    views = randi(8, numel(order), 1);
else
    views = ones(numel(order), 1);
end
nBatch = ceil(numel(order) / B);
bChip = cell(nBatch, 1);
bView = cell(nBatch, 1);
for b = 1:nBatch
    k = (b-1)*B + 1:min(b*B, numel(order));
    bChip{b} = order(k);
    bView{b} = views(k);
end
end

function ids = iDraw(pool, n)
% n items from pool without replacement, or whole passes over the pool and
% then the rest at random when the pool is smaller than n.
reps = floor(n / numel(pool));
ids = zeros(0, 1);
for r = 1:reps
    ids = [ids; pool(randperm(numel(pool)))]; %#ok<AGROW>
end
rest = n - reps * numel(pool);
ids = [ids; pool(randperm(numel(pool), rest))];
end
