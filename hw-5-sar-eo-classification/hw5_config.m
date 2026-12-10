function cfg = hw5_config()
%hw5_config - Shared settings for the Homework 5 scripts
%   cfg = hw5_config() returns a structure with the settings every
%   Homework 5 script uses, so that the data split, the networks, the
%   subspace models, the figures and the checks all describe the same
%   experiment. The fields are:
%
%     zipFile      - the challenge data, track2.zip, as downloaded
%     dataDir      - where track2.zip is extracted, outside the
%                    repository, since MATLAB's Current Folder browser and
%                    Git integration stall on 913k files
%     dataFile     - every SAR/EO pair and its split, written by
%                    hw5_q0_data
%     classNames   - the 10 vehicle classes, label 0 to 9
%     nTest        - test images per class, the last ones in order of
%                    track ID and image ID
%     nVal         - validation images per class, the ones just before
%                    the test images
%     inputSize    - SAR and EO are both resized to this for the networks
%     epochs       - epochs of every network run, each of 20,000 chips
%     q2PerClass   - Q2 training chips per class, all of the smallest class
%     q2Large      - Q2 Fisherface trained on up to this many per class
%     q2d0         - Q2 Eigenface dimensions tried on the validation chips
%     q2d2         - Q2 Laplacianface dimensions tried
%     kdJoint      - Q3 dimension of the joint EO-SAR PCA
%     pcaPerClass  - Q3 chips per class the joint PCA is fitted on
%     leafList     - Q3 appearance leaves per class
%     tripletWeights - Q3 weights of the triplet loss tried
%     margins      - Q3 triplet margins tried
%     seed         - random seed for the samples and the first network
%     seeds        - seeds of the repeated network runs
%     resultsDir   - folder the figures and numbers are written to
%     runsDir      - folder the trained networks are saved to
%
%   Example: The class names
%       cfg = hw5_config();
%       disp(cfg.classNames)
%
%   See also hw5_q0_data, hw5_train_cnn

%   Homework 5 - shared experiment definition.

here = fileparts(mfilename("fullpath"));

cfg = struct();
cfg.zipFile = fullfile(here, "track2.zip");
cfg.dataDir = fullfile(getenv("HOME"), "Data", "hw5-sar-eo-track2");
cfg.dataFile = fullfile(here, "hw5_data.mat");
cfg.classNames = ["sedan" "SUV" "pickup truck" "van" "box truck" "motorcycle" ...
    "flatbed truck" "bus" "pickup truck w/ trailer" "flatbed truck w/ trailer"];
cfg.nTest = 50;
cfg.nVal = 50;
cfg.inputSize = [64 64];
cfg.epochs = 30;
cfg.q2PerClass = 561;
cfg.q2Large = 5000;
cfg.q2d0 = [16 32 64 128 256];
cfg.q2d2 = [9 16 32 64];
cfg.kdJoint = 16;
cfg.pcaPerClass = 2000;
cfg.leafList = [2 4 8];
cfg.tripletWeights = [0.5 1];
cfg.margins = [0.2 0.5];
cfg.seed = 0;
cfg.seeds = [0 1 2];
cfg.resultsDir = fullfile(here, "results");
cfg.runsDir = fullfile(here, "runs");
end
