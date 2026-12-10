function done = hw5_run_queue(specs)
%hw5_run_queue - Run a list of network configurations one after another
%   done = hw5_run_queue(specs) calls hw5_run on every element of the
%   structure array or cell array specs in turn, skipping a run whose
%   file in runs/ already exists, and writes what each run prints to
%   runs/<name>.log. It is meant to be started as a batch job, so the
%   MATLAB session stays free while the networks train:
%
%       c = parcluster("Processes");
%       c.NumThreads = 4;
%       job = batch(c, @hw5_run_queue, 1, {specs}, Pool=0);
%
%   done lists the names of the runs that finished.
%
%   See also hw5_run, batch

%   Homework 5 - run queue.

cfg = hw5_config();
if ~isfolder(cfg.runsDir)
    mkdir(cfg.runsDir);
end
if isstruct(specs)
    specs = num2cell(specs);
end
done = strings(0, 1);
for k = 1:numel(specs)
    name = string(specs{k}.name);
    if isfile(fullfile(cfg.runsDir, name + ".mat"))
        continue
    end
    log = fullfile(cfg.runsDir, name + ".log");
    diary(log);
    try
        hw5_run(specs{k});
        done(end+1, 1) = name; %#ok<AGROW>
    catch err
        fprintf("%s failed: %s\n", name, getReport(err, "extended", "hyperlinks", "off"));
    end
    diary("off");
end
end
