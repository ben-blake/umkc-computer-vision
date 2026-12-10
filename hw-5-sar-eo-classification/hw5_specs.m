function specs = hw5_specs(part, chosen)
%hw5_specs - The network runs of Q1 and Q3
%   specs = hw5_specs("q1") returns the runs of baseline 1: TinyVGG on
%   SAR and EO as two channels, on SAR alone and on EO alone, each with
%   the seeds of cfg.seeds, then three single runs: two channels without
%   class balancing, two channels with the held-out tracks purged from
%   training, SAR started from the EO network, and two channels with
%   track-balanced sampling.
%
%   specs = hw5_specs("q3") returns the runs of the label-splitting and
%   triplet experiments. specs is a cell array of structures for
%   hw5_run_queue.
%
%   specs = hw5_specs("q3seeds", chosen) returns the PK baseline q3_pk
%   and the Q3 run named chosen, picked on the validation chips by
%   hw5_q3_triplet, with the other seeds of cfg.seeds.
%
%   See also hw5_run, hw5_run_queue, hw5_q1_cnn, hw5_q3_triplet

%   Homework 5 - experiment list.

arguments
    part (1,1) string {mustBeMember(part, ["q1" "q3" "q3seeds"])}
    chosen (1,1) string = ""
end

cfg = hw5_config();
E = cfg.epochs;
specs = {};
switch part
    case "q1"
        for m = ["both" "sar" "eo"]
            for s = cfg.seeds
                specs{end+1} = struct("name", sprintf("q1_%s_s%d", m, s), ...
                    "train", struct("Modality", m, "Epochs", E, "Seed", s)); %#ok<AGROW>
            end
        end
        specs{end+1} = struct("name", "q1_both_natural_s0", ...
            "train", struct("Modality", "both", "Epochs", E, "Seed", 0, "Sampling", "natural"));
        specs{end+1} = struct("name", "q1_both_purged_s0", "purge", true, ...
            "train", struct("Modality", "both", "Epochs", E, "Seed", 0));
        specs{end+1} = struct("name", "q1_sar_from_eo_s0", "init", "q1_eo_s0", ...
            "train", struct("Modality", "sar", "Epochs", E, "Seed", 0));
        specs{end+1} = struct("name", "q1_both_track_s0", ...
            "train", struct("Modality", "both", "Epochs", E, "Seed", 0, "Sampling", "track"));
    case "q3"
        targets = @(name) fullfile(cfg.runsDir, "targets_" + name + ".mat");
        pk = @(s) struct("Modality", "both", "Epochs", E, "Seed", s, "Sampling", "pk");
        % Label splitting alone, by the number of leaves, and the control
        % with the leaves shuffled within each class.
        specs{end+1} = struct("name", "q3_pk_s0", "train", pk(0));
        for L = cfg.leafList
            specs{end+1} = struct("name", sprintf("q3_split_L%d_s0", L), ...
                "train", pk(0), "targetsFile", targets("L" + L)); %#ok<AGROW>
        end
        specs{end+1} = struct("name", "q3_split_L4random_s0", "train", pk(0), ...
            "targetsFile", targets("L4_random"));
        % Label splitting with the triplet loss, a small grid of weight and
        % margin, and the triplet loss with class positives instead.
        for w = cfg.tripletWeights
            for mg = cfg.margins
                t = pk(0);
                t.TripletWeight = w;
                t.Margin = mg;
                specs{end+1} = struct("name", sprintf("q3_triplet_L4_w%g_m%g_s0", w, mg), ...
                    "train", t, "targetsFile", targets("L4")); %#ok<AGROW>
            end
        end
        t = pk(0);
        t.TripletWeight = cfg.tripletWeights(1);
        t.Margin = cfg.margins(1);
        t.TripletPositive = "class";
        specs{end+1} = struct("name", "q3_triplet_class_s0", "train", t, ...
            "targetsFile", targets("L4"));
        t = pk(0);
        t.TripletWeight = cfg.tripletWeights(1);
        t.Margin = cfg.margins(1);
        t.TripletPositive = "class";
        specs{end+1} = struct("name", "q3_pk_triplet_s0", "train", t);
    case "q3seeds"
        q3 = hw5_specs("q3");
        for name = ["q3_pk_s0" chosen]
            k = find(cellfun(@(x) string(x.name) == name, q3));
            assert(isscalar(k), "hw5_specs:chosen", "No Q3 run named %s.", name);
            for seed = cfg.seeds(2:end)
                spec = q3{k};
                spec.train.Seed = seed;
                spec.name = replace(string(spec.name), "_s0", "_s" + seed);
                specs{end+1} = spec; %#ok<AGROW>
            end
        end
end
end
