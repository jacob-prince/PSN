function run_equivalence(workdir)
% RUN_EQUIVALENCE  MATLAB half of tests/test_matlab_equivalence.py.
%
% Reads inputs.mat (data arrays, custom bases) and cases.json from <workdir>, runs
% psn on every case and writes matlab_results.mat.

    addpath(fileparts(fileparts(mfilename('fullpath'))));
    in = load(fullfile(workdir, 'inputs.mat'));
    cases = jsondecode(fileread(fullfile(workdir, 'cases.json')));
    out = struct();
    for i = 1:numel(cases)
        if iscell(cases), c = cases{i}; else, c = cases(i); end
        opt = c.opt;
        if isempty(opt), opt = struct(); end
        if isfield(opt, 'basis') && opt.basis(1) == '@'
            opt.basis = in.(opt.basis(2:end));
        end
        opt.wantfig = false;
        opt.wantverbose = false;
        r = psn(in.(c.data), c.method, opt);
        o = struct('denoiser', r.denoiser, 'denoiseddata', r.denoiseddata, 'knob', r.knob, ...
                   'weights', r.weights, 'source', r.operating_point.source, 'method', r.method);
        if ischar(r.opt_used.basis), o.basis = r.opt_used.basis; else, o.basis = 'custom'; end
        if ~isempty(r.denoiseddata_crossfit), o.crossfit = r.denoiseddata_crossfit; end
        o.fullfit = r.denoiseddata_fullfit;
        o.output = r.output;
        names = {'analytic', 'crossval'};
        for j = 1:2
            if ~isempty(r.tradeoff.(names{j}))
                o.(['curve_' names{j}]) = cols(r.tradeoff.(names{j}));
                o.(['point_' names{j}]) = cols(r.operating_point.(names{j}));
            end
        end
        if ~isempty(r.tradeoff.crossval_se)
            o.curve_se = cols(r.tradeoff.crossval_se);
            o.point_se = cols(r.operating_point.crossval_se);
        end
        if ~isempty(r.comparison)
            f = fieldnames(r.comparison);
            for j = 1:numel(f)
                pt = r.comparison.(f{j}).operating_point;
                if isempty(pt.knob), continue; end
                o.(['cmp_knob_' f{j}]) = pt.knob;
                if ~isempty(pt.crossval), o.(['cmp_crossval_' f{j}]) = cols(pt.crossval); end
                if ~isempty(pt.analytic), o.(['cmp_analytic_' f{j}]) = cols(pt.analytic); end
            end
        end
        out.(sprintf('case%d', i)) = o;
    end
    save(fullfile(workdir, 'matlab_results.mat'), '-struct', 'out');
end

function M = cols(s)
    M = [s.distortion, s.tuning, s.gain, s.noise_left, s.error_removed];
end
