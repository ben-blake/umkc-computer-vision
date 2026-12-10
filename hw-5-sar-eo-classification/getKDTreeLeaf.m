function leaf = getKDTreeLeaf(tree, Z)
%getKDTreeLeaf - Leaf of a kd-tree that each row falls in
%   leaf = getKDTreeLeaf(tree, Z) follows every row of Z down the tree
%   from getKDTreeLabels, left when its value in the node's dimension is
%   at most the node's threshold and right otherwise, and returns the
%   leaf it reaches.
%
%   Example: The leaves of the training rows reproduce
%       Z = randn(500, 3);
%       [leaf, tree] = getKDTreeLabels(Z, 3);
%       isequal(leaf, getKDTreeLeaf(tree, Z))
%
%   See also getKDTreeLabels

%   Homework 5, Q3 - kd-tree partition.

arguments
    tree (1,:) struct
    Z (:,:) double
end

node = ones(size(Z, 1), 1);
isLeaf = [tree.leaf]' > 0;
while true
    active = find(~isLeaf(node));
    if isempty(active)
        break
    end
    nd = node(active);
    dims = [tree(nd).dim]';
    thr = [tree(nd).threshold]';
    v = Z(sub2ind(size(Z), active, dims));
    goLeft = v <= thr;
    lefts = [tree(nd).left]';
    rights = [tree(nd).right]';
    node(active) = rights;
    node(active(goLeft)) = lefts(goLeft);
end
leaf = [tree(node).leaf]';
end
