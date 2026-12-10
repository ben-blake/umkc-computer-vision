function hw5_batch(script)
%hw5_batch - Run a Homework 5 script as a batch job with a log file
%   hw5_batch(script) runs the named script in this function's workspace
%   and keeps its Command Window output in runs/<script>.log, so a long
%   step can be followed while it runs. Nothing comes back with the job,
%   which keeps the large arrays out of the job storage.
%
%   Example: Data preparation with three workers
%       c = parcluster("Processes");
%       job = batch(c, @hw5_batch, 0, {"hw5_q0_data"}, Pool=3, ...
%           CurrentFolder=pwd, AutoAddClientPath=false);
%
%   See also hw5_run_queue

%   Homework 5 - long steps.

arguments
    script (1,1) string
end

cfg = hw5_config();
if ~isfolder(cfg.runsDir)
    mkdir(cfg.runsDir);
end
log = fullfile(cfg.runsDir, script + ".log");
if isfile(log)
    delete(log);
end
diary(log);
cleanup = onCleanup(@() diary("off"));
fprintf("%s started %s\n", script, string(datetime("now")));
try
    iRun(script);
catch err
    fprintf("%s\n", getReport(err, "extended", "hyperlinks", "off"));
end
fprintf("%s finished %s\n", script, string(datetime("now")));
end

function iRun(script)
% Its own workspace, so the clear at the top of a script leaves the log
% alone.
run(script);
end
