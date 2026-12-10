function x = hw5_view(x, v)
%hw5_view - One of the 8 flips and rotations of a chip
%   x = hw5_view(x, v) returns view v of the chip or chips x, an
%   H-by-W-by-... array, for v = 1 to 8. Views 1 to 4 are rotations by
%   0, 90, 180 and 270 degrees, and views 5 to 8 the same rotations of
%   the chip flipped left to right, which is the augmentation of
%   tinyvgg_batch.m: a flip with probability 1/2, then rot90 by a random
%   multiple. All channels and pages get the same view.
%
%   Example: The 8 views of a chip
%       x = magic(4);
%       views = arrayfun(@(v) hw5_view(x, v), 1:8, UniformOutput=false);
%
%   See also hw5_train_cnn, rot90

%   Homework 5 - D4 augmentation.

arguments
    x
    v (1,1) double {mustBeMember(v, 1:8)}
end

if v > 4
    x = x(:, end:-1:1, :, :);
end
x = rot90(x, mod(v - 1, 4));
end
