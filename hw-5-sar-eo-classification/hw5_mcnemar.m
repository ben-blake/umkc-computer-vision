function [p, onlyA, onlyB] = hw5_mcnemar(predA, predB, truth)
%hw5_mcnemar - McNemar's exact test between two classifiers
%   [p, onlyA, onlyB] = hw5_mcnemar(predA, predB, truth) compares two
%   sets of predictions for the same test images. onlyA is the number of
%   images A gets right and B gets wrong, onlyB the reverse, and p is the
%   two-sided exact p-value of the hypothesis that the two are equally
%   likely, a binomial test on the onlyA + onlyB discordant images.
%
%   Example: Two classifiers that differ on 10 images
%       truth = zeros(100, 1);
%       a = truth; a(1:8) = 1;
%       b = truth; b(9:10) = 1;
%       [p, onlyA, onlyB] = hw5_mcnemar(a, b, truth)
%
%   See also binocdf

%   Homework 5 - paired significance test.

arguments
    predA (:,1)
    predB (:,1)
    truth (:,1)
end

rightA = predA == truth;
rightB = predB == truth;
onlyA = sum(rightA & ~rightB);
onlyB = sum(~rightA & rightB);
n = onlyA + onlyB;
if n == 0
    p = 1;
else
    p = min(1, 2 * binocdf(min(onlyA, onlyB), n, 0.5));
end
end
