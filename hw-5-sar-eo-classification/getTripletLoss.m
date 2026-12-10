function [loss, stats] = getTripletLoss(e, target, cls, margin, positive)
%getTripletLoss - Batch-hard triplet loss on L2-normalized embeddings
%   loss = getTripletLoss(e, target, cls, margin, positive) returns the
%   batch-hard triplet loss of Hermans et al. (2017) for the d-by-n
%   embeddings e of a minibatch, one column per chip. Each column is
%   scaled to unit length, and for every anchor the farthest positive
%   and the closest negative in the minibatch give the hinge
%   max(margin + dPos - dNeg, 0), with Euclidean distances. The loss is
%   the mean hinge over the anchors that have both a positive and a
%   negative.
%
%   target and cls are the n training targets and classes of the chips.
%   positive is "target", where a positive has the anchor's target and a
%   chip of the same class with another target is neither positive nor
%   negative, or "class", where a positive has the anchor's class. A
%   negative always has another class.
%
%   [loss, stats] = getTripletLoss(___) also returns [share of anchors
%   with a nonzero hinge, mean dPos, mean dNeg] over those anchors, or
%   zeros when there are none.
%
%   e may be a dlarray, so the loss can be differentiated.
%
%   Example: Four chips of two classes, two targets in class 1
%       e = randn(128, 4);
%       loss = getTripletLoss(e, [1 2 3 3], [1 1 2 2], 0.2, "class")
%
%   See also hw5_train_cnn

%   Homework 5, Q3 - triplet loss.

arguments
    e
    target (:,1) double
    cls (:,1) double
    margin (1,1) double
    positive (1,1) string {mustBeMember(positive, ["target" "class"])}
end

if isa(e, "dlarray")
    e = stripdims(e);
end
e = e ./ sqrt(sum(e.^2, 1) + 1e-12);
n = numel(cls);
D2 = max(2 - 2 * (e' * e), 0);
D = sqrt(D2 + 1e-12);
sameClass = cls == cls';
if positive == "target"
    pos = target == target';
else
    pos = sameClass;
end
pos = pos & ~eye(n);
neg = ~sameClass;
% Distances are at most 2 on the unit sphere, so adding 4 keeps every
% non-negative out of the minimum.
dPos = max(D .* pos, [], 2);
dNeg = min(D + 4 * ~neg, [], 2);
valid = any(pos, 2) & any(neg, 2);
hinge = max(margin + dPos - dNeg, 0);
loss = sum(hinge .* valid) / max(sum(valid), 1);
if nargout > 1
    h = iData(hinge);
    dp = iData(dPos);
    dn = iData(dNeg);
    if any(valid)
        stats = double([mean(h(valid) > 0) mean(dp(valid)) mean(dn(valid))]);
    else
        stats = [0 0 0];
    end
end
end

function x = iData(x)
if isa(x, "dlarray")
    x = extractdata(x);
end
end
