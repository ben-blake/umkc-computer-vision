function [leaf, tree] = getKDTreeLabels(Z, depth)
%getKDTreeLabels - Appearance labels from a kd-tree partition
%   leaf = getKDTreeLabels(Z, depth) partitions the rows of the n-by-d
%   matrix Z with a kd-tree of the given depth and returns the leaf, 1 to
%   2^depth, of every row. Each node splits its rows along the dimension
%   in which they vary most, at their median: rows with a value up to the
%   median go left, the others right. Depth 0 gives every row leaf 1.
%
%   [leaf, tree] = getKDTreeLabels(Z, depth) also returns the tree as a
%   structure array of nodes with the fields dim, threshold, left, right
%   and leaf, node 1 being the root. A node with leaf > 0 is a leaf.
%   getKDTreeLeaf(tree, Znew) assigns new rows with the same rules.
%
%   Example: Four appearance labels of 2-D points
%       Z = randn(1000, 2);
%       [leaf, tree] = getKDTreeLabels(Z, 2);
%       gscatter(Z(:, 1), Z(:, 2), leaf)
%
%   See also getKDTreeLeaf, KDTreeSearcher

%   Homework 5, Q3 - kd-tree partition.

arguments
    Z (:,:) double
    depth (1,1) double {mustBeInteger, mustBeNonnegative}
end

n = size(Z, 1);
leaf = zeros(n, 1);
tree = struct("dim", {}, "threshold", {}, "left", {}, "right", {}, "leaf", {});
% Nodes are expanded breadth first from a queue of row sets.
queue = {(1:n)'};
level = 0;
nextLeaf = 1;
tree(1).leaf = 0;
nodeOf = 1;                                    % node index of each queue entry
while ~isempty(queue)
    if level == depth
        for q = 1:numel(queue)
            leaf(queue{q}) = nextLeaf;
            tree(nodeOf(q)).leaf = nextLeaf;
            nextLeaf = nextLeaf + 1;
        end
        break
    end
    newQueue = cell(1, 2 * numel(queue));
    newNode = zeros(1, 2 * numel(queue));
    for q = 1:numel(queue)
        rows = queue{q};
        x = Z(rows, :);
        [~, dim] = max(var(x, 0, 1));
        m = median(x(:, dim));
        goLeft = x(:, dim) <= m;
        node = nodeOf(q);
        tree(node).dim = dim;
        tree(node).threshold = m;
        tree(node).leaf = 0;
        tree(node).left = numel(tree) + 1;
        tree(node).right = numel(tree) + 2;
        tree(numel(tree) + 2).leaf = 0;
        newQueue{2*q - 1} = rows(goLeft);
        newQueue{2*q} = rows(~goLeft);
        newNode(2*q - 1) = tree(node).left;
        newNode(2*q) = tree(node).right;
    end
    queue = newQueue;
    nodeOf = newNode;
    level = level + 1;
end
end
