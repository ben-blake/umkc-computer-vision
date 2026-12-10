function F = hw5_joint(sar, eo)
%hw5_joint - Joint EO-SAR vector of every chip pair
%   F = hw5_joint(sar, eo) returns the n-by-4160 single matrix of joint
%   vectors of the 56-by-56-by-n SAR and 32-by-32-by-n EO chips: each
%   chip's 3136 SAR and 1024 EO pixels, each block standardized to zero
%   mean and unit standard deviation over the chip and divided by the
%   square root of its length, so that both have unit length and SAR,
%   with three times as many pixels, does not outweigh EO.
%
%   Example: Joint vectors of 10 pairs
%       D = load("hw5_data.mat", "sar", "eo");
%       F = hw5_joint(D.sar(:, :, 1:10), D.eo(:, :, 1:10));
%
%   See also hw5_q3_labels, getKDTreeLabels

%   Homework 5, Q3 - joint representation.

arguments
    sar (:,:,:) uint8
    eo (:,:,:) uint8
end

n = size(sar, 3);
F = [iBlock(reshape(sar, [], n)) iBlock(reshape(eo, [], n))];
end

function B = iBlock(P)
B = single(P)';
B = B - mean(B, 2);
B = B ./ max(std(B, 1, 2), 1e-6) / sqrt(size(B, 2));
end
