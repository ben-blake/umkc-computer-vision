function hw5_plot_confusion(ax, cm, classNames, titleText)
%hw5_plot_confusion - Draw a confusion matrix with its counts
%   hw5_plot_confusion(ax, cm, classNames, titleText) draws the confusion
%   matrix cm, true class down the rows and predicted class across, in
%   the axes ax. Each cell is shaded by its share of the row and shows
%   its count, and the axes are labeled with the class numbers 0 to 9;
%   classNames gives the names in the y-axis tick labels.
%
%   Example: A confusion matrix of 500 test chips
%       cm = confusionmat(truth, pred, Order=0:9);
%       hw5_plot_confusion(gca, cm, hw5_config().classNames, "test")
%
%   See also confusionmat, hw5_q1_cnn

%   Homework 5 - confusion matrix figure.

arguments
    ax (1,1) matlab.graphics.axis.Axes
    cm (:,:) double
    classNames (1,:) string
    titleText = ""
end

k = size(cm, 1);
share = cm ./ max(sum(cm, 2), 1);
imagesc(ax, share, [0 1]);
colormap(ax, flipud(gray(256)));
axis(ax, "image");
hold(ax, "on");
for i = 1:k
    for j = 1:k
        if cm(i, j) > 0
            if share(i, j) > 0.5
                color = "w";
            else
                color = "k";
            end
            text(ax, j, i, string(cm(i, j)), HorizontalAlignment="center", ...
                FontSize=8, Color=color);
        end
    end
end
hold(ax, "off");
ax.XTick = 1:k;
ax.YTick = 1:k;
ax.XTickLabel = string(0:k-1);
ax.YTickLabel = string(0:k-1)' + " " + classNames(:);
ax.FontSize = 8;
xlabel(ax, "predicted class");
ylabel(ax, "true class");
title(ax, titleText, FontSize=9);
end
