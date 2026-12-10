%hw5_port_reference - Reference numbers for checking colab/hw5_torch.py
%   Builds TinyVGG with every weight, bias and input pixel given by a
%   formula of its index, so that colab/hw5_torch.py can build exactly the
%   same network and minibatch, and prints the logits, the loss, the
%   gradient norm and the parameters after one training step of
%   hw5_train_cnn: weight decay, clipping and Adam. Everything is in double
%   precision; in single precision the triplet term of this example, whose
%   embeddings are only 1.5e-3 apart, depends on the order of summation.
%   The port, also in double, must print the same numbers.
%
%   See also getTinyVGG, hw5_train_cnn, getTripletLoss

%   Homework 5 - checks of the PyTorch port.

net = getTinyVGG([64 64 2], 10);
L = net.Learnables;
for k = 1:height(L)
    v = extractdata(L.Value{k});
    sz = size(v);
    switch L.Parameter(k)
        case "Bias"
            o = (1:numel(v))';
            v(:) = 0.01 * cos(0.5 * o);
        case "Weights"
            if L.Layer(k) == "fc1"
                % columns in MATLAB's flatten order: row h, column w, channel c
                [out, h, w, c] = ndgrid(1:256, 1:8, 1:8, 1:64);
                v = reshape(0.02 * sin(0.17 * out + 0.07 * c + 0.13 * h + 0.19 * w), 256, []);
            elseif numel(sz) == 2
                [out, in] = ndgrid(1:sz(1), 1:sz(2));
                v = 0.03 * sin(0.17 * out + 0.07 * in);
            else
                [h, w, in, o] = ndgrid(1:sz(1), 1:sz(2), 1:sz(3), 1:sz(4));
                v = 0.05 * sin(0.37 * o + 0.11 * in + 0.23 * h + 0.31 * w);
            end
    end
    L.Value{k} = dlarray(double(v));
end
net.Learnables = L;
[h, w, c, b] = ndgrid(1:64, 1:64, 1:2, 1:4);
x = dlarray(double(0.5 * sin(0.05 * h .* c + 0.07 * w + 0.9 * b)), "SSCB");
target = [3; 7; 7; 1];
cls = [1; 1; 1; 2];

[z, e] = forward(net, x, Outputs=["fc3" "fc2"]);
z = double(extractdata(z));
fprintf("logits: sum %.6f, first column %s\n", sum(z(:)), mat2str(z(:, 1)', 6));
[loss, grad] = dlfeval(@iLoss, net, x, target, cls, 0);
gNorm = sqrt(sum(cellfun(@(g) sum(double(extractdata(g)).^2, "all"), grad.Value)));
fprintf("CE %.6f, gradient norm %.6f\n", loss, gNorm);
[lossT, gradT] = dlfeval(@iLoss, net, x, target, cls, 0.5);
fprintf("CE + 0.5 triplet %.6f, gradient norm %.6f\n", lossT, ...
    sqrt(sum(cellfun(@(g) sum(double(extractdata(g)).^2, "all"), gradT.Value))));

% One step as hw5_train_cnn takes it.
isWeight = net.Learnables.Parameter == "Weights";
grad.Value(isWeight) = cellfun(@(g, w) g + 1e-4 * w, grad.Value(isWeight), ...
    net.Learnables.Value(isWeight), UniformOutput=false);
gNorm = sqrt(sum(cellfun(@(g) sum(double(extractdata(g)).^2, "all"), grad.Value)));
factor = min(1, 5 / max(gNorm, 1e-20));
grad.Value = cellfun(@(g) g * factor, grad.Value, UniformOutput=false);
net2 = adamupdate(net, grad, [], [], 1, 1e-3, 0.9, 0.999, 1e-8 * sqrt(1 - 0.999));
p = cellfun(@(v) double(extractdata(v(:))), net2.Learnables.Value, UniformOutput=false);
p = vertcat(p{:});
p0 = cellfun(@(v) double(extractdata(v(:))), net.Learnables.Value, UniformOutput=false);
p0 = vertcat(p0{:});
fprintf("after one step: decayed norm %.6f, clip factor %.6f, sum of changes %.9f, sum of squared changes %.6e\n", ...
    gNorm, factor, sum(p - p0), sum((p - p0).^2));

function [loss, grad] = iLoss(net, x, target, cls, tw)
[z, e] = forward(net, x, Outputs=["fc3" "fc2"]);
n = numel(target);
T = full(sparse(target, 1:n, 1, 10, n));
zs = z - max(z, [], 1);
logp = zs - log(sum(exp(zs), 1));
loss = -sum(logp .* T, "all") / n;
if tw > 0
    loss = loss + tw * getTripletLoss(e, [1; 2; 2; 3], cls, 0.2, "target");
end
grad = dlgradient(loss, net.Learnables);
loss = double(extractdata(loss));
end
