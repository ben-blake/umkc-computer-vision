function net = getTinyVGG(inputSize, numClasses, opts)
%getTinyVGG - The course TinyVGG network for 64 by 64 SAR and EO chips
%   net = getTinyVGG(inputSize, numClasses) returns an initialized
%   dlnetwork with the layers of the TinyVGG network shared in class:
%   three 3-by-3 convolutions of stride 2 and padding 1 with 16, 32 and
%   64 filters, each followed by a ReLU, then fully connected layers of
%   256 and 128 units with ReLU and a last fully connected layer with
%   numClasses outputs. inputSize is [height width channels], so
%   [64 64 2] is SAR and EO stacked as two channels. The network returns
%   logits; the softmax is applied in the loss.
%
%   The weights are initialized as in tinyvgg_nn.m: zero-mean normal
%   with variance 2/fanIn for every layer followed by a ReLU, He
%   initialization, and 1/fanIn for the last layer, with zero biases.
%
%   net = getTinyVGG(___, Seed=s) seeds the initialization.
%
%   Example: SAR and EO at 64 by 64, 10 classes
%       net = getTinyVGG([64 64 2], 10);
%       analyzeNetwork(net)
%
%   See also hw5_train_cnn, dlnetwork

%   Homework 5 - TinyVGG for SAR/EO.

arguments
    inputSize (1,3) double {mustBeInteger, mustBePositive}
    numClasses (1,1) double {mustBeInteger, mustBePositive}
    opts.Seed (1,1) double = 0
end

he = @(sz) iNormal(sz, 2);
last = @(sz) iNormal(sz, 1);
layers = [
    imageInputLayer(inputSize, Normalization="none", Name="input")
    convolution2dLayer(3, 16, Stride=2, Padding=1, WeightsInitializer=he, Name="conv1")
    reluLayer(Name="relu1")
    convolution2dLayer(3, 32, Stride=2, Padding=1, WeightsInitializer=he, Name="conv2")
    reluLayer(Name="relu2")
    convolution2dLayer(3, 64, Stride=2, Padding=1, WeightsInitializer=he, Name="conv3")
    reluLayer(Name="relu3")
    fullyConnectedLayer(256, WeightsInitializer=he, Name="fc1")
    reluLayer(Name="relu4")
    fullyConnectedLayer(128, WeightsInitializer=he, Name="fc2")
    reluLayer(Name="relu5")
    fullyConnectedLayer(numClasses, WeightsInitializer=last, Name="fc3")];

old = rng(opts.Seed, "twister");
cleanup = onCleanup(@() rng(old));
net = dlnetwork(layers);
end

function W = iNormal(sz, gain)
% Convolution weights are h-by-w-by-in-by-out and fully connected weights
% out-by-in, so the fan-in is every dimension but the last for a
% convolution and the second for a fully connected layer.
if numel(sz) == 4
    fanIn = prod(sz(1:3));
else
    fanIn = sz(2);
end
W = randn(sz, "single") * sqrt(gain / fanIn);
end
