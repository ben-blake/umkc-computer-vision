function [p, emb, pTarget] = hw5_predict_cnn(model, X, opts)
%hw5_predict_cnn - Class probabilities of a trained TinyVGG
%   p = hw5_predict_cnn(model, X) normalizes the 64-by-64-by-C-by-N uint8
%   chips X with the training statistics in model and returns the N-by-10
%   class probabilities of model.net. A network trained on finer targets
%   gives the probability of a class as the sum over its targets.
%
%   [p, emb, pTarget] = hw5_predict_cnn(___) also returns the N-by-128
%   fc2 output, L2-normalized, which is the embedding the triplet loss
%   acts on, and the N-by-T target probabilities.
%
%   p = hw5_predict_cnn(___, Net="last") uses the network after the last
%   epoch instead of the one kept by validation.
%
%   See also hw5_train_cnn, getTinyVGG

%   Homework 5 - TinyVGG inference.

arguments
    model (1,1) struct
    X (:,:,:,:) uint8
    opts.Net (1,1) string {mustBeMember(opts.Net, ["best" "last"])} = "best"
end

if opts.Net == "last"
    net = model.netLast;
else
    net = model.net;
end
n = size(X, 4);
nT = size(model.toClass, 1);
pTarget = zeros(n, nT, "single");
emb = zeros(n, 128, "single");
for s = 1:512:n
    k = s:min(s + 511, n);
    x = dlarray((single(X(:, :, :, k)) / 255 - model.normalization.mean) ./ model.normalization.std, "SSCB");
    if nargout > 1
        [z, e] = predict(net, x, Outputs=["fc3" "fc2"]);
        e = extractdata(e);
        emb(k, :) = (e ./ sqrt(sum(e.^2, 1) + 1e-12))';
    else
        z = predict(net, x);
    end
    z = extractdata(z);
    z = exp(z - max(z, [], 1));
    pTarget(k, :) = (z ./ sum(z, 1))';
end
p = pTarget * model.toClass;
end
