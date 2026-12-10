function hw5_save_figure(fig, name)
%hw5_save_figure - Export a figure to results/ the way every script does
%   hw5_save_figure(fig, name) gives the figure fig the light theme,
%   hides the axes toolbars so they do not end up in the image, and
%   writes it to results/name at 150 dpi.
%
%   Example: Save a plot
%       fig = figure; plot(1:10);
%       hw5_save_figure(fig, "example.png")
%
%   See also exportgraphics, hw5_config

%   Homework 5 - figure export.

arguments
    fig (1,1) matlab.ui.Figure
    name (1,1) string
end

cfg = hw5_config();
if ~isfolder(cfg.resultsDir)
    mkdir(cfg.resultsDir);
end
theme(fig, "light");
for ax = findall(fig, "Type", "axes")'
    ax.Toolbar.Visible = "off";
end
drawnow;
exportgraphics(fig, fullfile(cfg.resultsDir, name), Resolution=150);
end
