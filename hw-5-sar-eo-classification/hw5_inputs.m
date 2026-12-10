function X = hw5_inputs(sar, eo, inputSize, modality)
%hw5_inputs - SAR and EO chips resized and stacked for the network
%   X = hw5_inputs(sar, eo, inputSize, modality) resizes the 56-by-56-by-N
%   SAR chips and the 32-by-32-by-N EO chips to inputSize with bicubic
%   interpolation and returns them as an H-by-W-by-C-by-N uint8 array.
%   modality is "sar" or "eo" for one channel, or "both" for SAR in
%   channel 1 and EO in channel 2.
%
%   Example: Two-channel inputs of the first 10 chips
%       D = load("hw5_data.mat", "sar", "eo");
%       X = hw5_inputs(D.sar(:, :, 1:10), D.eo(:, :, 1:10), [64 64], "both");
%
%   See also hw5_q0_data, hw5_train_cnn

%   Homework 5 - network inputs.

arguments
    sar (:,:,:) uint8
    eo (:,:,:) uint8
    inputSize (1,2) double {mustBeInteger, mustBePositive}
    modality (1,1) string {mustBeMember(modality, ["sar" "eo" "both"])}
end

% imresize works on the first two dimensions of every page, and rounds
% and clips back to uint8.
S = imresize(sar, inputSize, "bicubic");
E = imresize(eo, inputSize, "bicubic");
n = size(sar, 3);
switch modality
    case "sar"
        X = reshape(S, [inputSize 1 n]);
    case "eo"
        X = reshape(E, [inputSize 1 n]);
    case "both"
        X = permute(cat(4, S, E), [1 2 4 3]);
end
end
