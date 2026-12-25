function test_psn()
% TEST_PSN  Tests of psn.m: two methods, two bases, one signal distortion budget.
%
% Mirrors the core of tests/test_psn.py. Numerical agreement with Python is checked
% separately by tests/test_matlab_equivalence.py.

    addpath(fileparts(fileparts(mfilename('fullpath'))));
    q = struct('wantfig', false, 'wantverbose', false);
    [data, s] = simulate(20, 120, 4, 1.0, 0);

    % ---- API ----
    r = psn(simulate(20, 150, 3, 3.0, 0), 'shrinkage', q);
    assert(strcmp(r.method, 'shrinkage') && strcmp(r.opt_used.basis, 'snr'));
    op = r.operating_point;
    assert(op.budget == 0.05 && strcmp(op.source, 'crossval') && op.crossval.distortion <= 0.05 + 1e-12);
    a = psn(data, 'truncation', setf(q, 'distortion', 0.02));
    b = psn(data, setf(setf(q, 'method', 'truncation'), 'distortion', 0.02));
    assert(isequal(a.denoiseddata, b.denoiseddata), 'call forms agree');
    bad = {{'standard', q}, {setf(q, 'criterion', 'prediction')}, {setf(q, 'basis', 'difference')}, ...
           {setf(q, 'distortion', -1)}, {setf(q, 'blend', 1.5)}, {setf(q, 'ndims', 3)}, ...
           {'truncation', setf(q, 'ndims', 99)}, {setf(q, 'calibrate_folds', 1)}};
    for i = 1:numel(bad)
        assert(throws(@() psn(data, bad{i}{:})), sprintf('bad input %d should raise', i));
    end

    % ---- the four denoisers ----
    for method = {'shrinkage', 'truncation'}
        for basis = {'snr', 'signal'}
            r = psn(data, method{1}, setf(q, 'basis', basis{1}));
            D = (r.fullbasis .* r.weights') * r.fullbasis_dual;
            if strcmp(method{1}, 'shrinkage'), D = (1 - r.knob) * eye(20) + r.knob * D; end
            assert(max(abs(r.denoiser' - D), [], 'all') < 1e-8, 'denoiser = basis x weights x dual');
            m = r.unit_means;
            assert(max(abs(r.denoiseddata_fullfit - (r.denoiser' * (mean(data, 3) - m) + m)), [], 'all') < 1e-12);
        end
    end
    r = psn(data, 'shrinkage', setf(q, 'blend', 1));
    g = r.gsn_result;
    wiener = g.cSb / (g.cSb + g.cNb / size(data, 3));
    assert(r.knob == 1 && max(abs(r.denoiser' - wiener), [], 'all') < 1e-6, 'full filter is Wiener');
    rw = psn(data, 'wiener', q); rs = psn(data, 'shrinkage', setf(setf(q, 'basis', 'snr'), 'distortion', []));
    assert(strcmp(rw.method, 'shrinkage') && strcmp(rw.opt_used.basis, 'snr') && isempty(rw.operating_point.budget) && rw.knob == rs.knob && isequal(rw.denoiseddata, rs.denoiseddata), 'wiener = SNR shrinkage at the best estimated blend');
    assert(throws(@() psn(data, 'wiener', setf(q, 'basis', 'signal'))), 'wiener with another basis raises');
    r = psn(data, 'truncation', setf(setf(q, 'basis', 'snr'), 'ndims', 3));
    D = r.denoiser';
    assert(max(abs(D * D - D), [], 'all') < 1e-8, 'SNR truncation is a projection');
    V = psn(data, 'truncation', q).fullbasis;
    assert(max(abs(V' * V - eye(size(V, 2))), [], 'all') < 1e-10, 'signal basis orthonormal');

    % ---- the knob ----
    r = psn(data, setf(q, 'blend', 0.3));
    full = psn(data, setf(q, 'blend', 1)).denoiser;
    assert(max(abs(r.denoiser - (0.7 * eye(20) + 0.3 * full)), [], 'all') < 1e-12, 'blend');
    t.p = 0.3; t.q = 0.35; t.n0 = 1; t.n1 = -0.3; t.n2 = 0;    % the error keeps falling up to the full blend
    a = blend_for_budget(t, 0.05, 'total');
    assert(abs(tradeoff_curves('shrinkage', t, a).distortion - 0.05) < 1e-12, 'total closed form');
    a = blend_for_budget(t, 0.05, 'tuning');
    assert(abs(tradeoff_curves('shrinkage', t, a).tuning - 0.05) < 1e-12, 'tuning closed form');
    pk = t; pk.n2 = 0.3;                                       % error lowest at blend 0.5
    assert(blend_for_budget(t, []) == 1 && abs(blend_for_budget(pk, []) - 0.5) < 1e-12, 'no budget: most error removed');
    assert(abs(blend_for_budget(pk, 0.9, 'total') - 0.5) < 1e-12 && abs(blend_for_budget(pk, 0.03, 'total') - sqrt(0.1)) < 1e-12, 'budget caps the blend');
    c = [0; .5; .8; .96; 1];
    tt = struct('c', c, 'o', c, 'noise', [0; .1; .2; .3; .4], 'n0', 0.4);
    assert(rank_for_budget(tt, 0.05) == 3, 'within budget, most error removed');
    assert(isempty(rank_for_budget(struct('c', c(1:3), 'o', c(1:3), 'noise', tt.noise(1:3), 'n0', 0.4), 0.05)));
    assert(~tradeoff_reliable('shrinkage', struct('p', -0.1, 'q', 0.2, 'n0', 1), 0.05), 'negative estimate');
    rev = struct('p', 4, 'q', 2, 'n0', 1, 'n1', -4, 'n2', 0);            % full filter reverses the signal
    assert(tradeoff_curves('shrinkage', rev, 1).tuning == 1 && blend_for_budget(rev, 0.05, 'tuning') == 0);
    B = orth(randn(20, 3));
    assert(throws(@() psn(data, 'truncation', setf(q, 'basis', B))), 'infeasible budget raises');
    zero = struct('cSb', zeros(20), 'cNb', zeros(20));
    r0 = psn(data, 'shrinkage', setf(setf(q, 'gsn_result', zero), 'calibrate', 'analytic'));
    assert(all(isfinite(r0.denoiser(:))), 'zero covariances stay finite');
    noisy = simulate(20, 150, 3, 3.0, 0);
    k = arrayfun(@(d) psn(noisy, 'shrinkage', setf(q, 'distortion', d)).knob, [1e-5 1e-3 0.05]);
    assert(k(1) <= k(2) && k(2) <= k(3) && k(1) < k(3), 'tighter budget denoises less');

    % ---- the estimates ----
    tr = psn(data, 'shrinkage', q).tradeoff;
    assert(numel(tr.knob) == 101 && abs(tr.crossval.distortion(1)) < 1e-12);
    assert(max(abs(tr.crossval.tuning + tr.crossval.gain - tr.crossval.distortion)) < 1e-12);
    err = zeros(6, 2);
    for seed = 0:5
        [d, s] = simulate(20, 150, 3, 3.0, seed);
        cal = {'crossval', 'analytic'};
        for j = 1:2
            r = psn(d, setf(setf(q, 'blend', 1), 'calibrate', cal{j}));
            Ds = r.denoiser' * s;
            err(seed + 1, j) = r.operating_point.(cal{j}).distortion - sum((Ds(:) - s(:)) .^ 2) / sum(s(:) .^ 2);
        end
    end
    assert(abs(mean(err(:, 1))) < 0.05, 'cross-validated distortion tracks the true value');
    fprintf('distortion estimate minus true value: crossval %+.4f, analytic %+.4f\n', mean(err));

    % ---- the budget against ground truth ----
    % Known signal with a 1/i spectrum and correlated noise; without a budget the full
    % filters distort the signal by 8-20%, so a budget of a few percent decides the knob.
    cells = {'shrinkage', 'snr'; 'shrinkage', 'signal'; 'truncation', 'signal'; 'truncation', 'snr'};
    ww = warning('off', 'PSN:calibrate');
    for ci = 1:size(cells, 1)
        delivered = zeros(8, 3);
        for seed = 0:7
            [d, s] = simulate_hard(seed);
            budgets = {0.02, 0.05, []};
            for bi = 1:3
                o = setf(setf(q, 'basis', cells{ci, 2}), 'distortion', budgets{bi});
                Ds = psn(d, cells{ci, 1}, o).denoiser' * s;
                delivered(seed + 1, bi) = sum((Ds(:) - s(:)) .^ 2) / sum(s(:) .^ 2);
            end
        end
        m = mean(delivered);
        fprintf('%s / %s: true distortion %.3f (2%% budget), %.3f (5%% budget), %.3f (no budget)\n', ...
                cells{ci, 1}, cells{ci, 2}, m);
        % Truncation moves in whole dimensions, so it can land well inside a small budget.
        least = 0.5; if strcmp(cells{ci, 1}, 'truncation'), least = 0.25; end
        assert(m(1) <= 1.25 * 0.02 && m(1) >= least * 0.02, 'a 2% budget is delivered on known signal');
        assert(m(2) <= 1.25 * 0.05 && m(2) >= least * 0.05, 'a 5% budget is delivered on known signal');
        assert(m(1) < m(2) && m(2) < m(3) && m(3) > 0.07, 'the budget binds and orders the distortion');
        assert(sum(delivered(:, 2) > 0.10) <= 2, 'few datasets above twice the 5% budget');
    end
    warning(ww);

    % ---- an unreliable held-out estimate, against ground truth ----
    % Too little data (3 units x 20 conditions): whenever the held-out estimate cannot set
    % the knob, the true distortion delivered must stay within the budget.
    ww = warning('off', 'PSN:calibrate');
    nfail = 0; worst = 0;
    for seed = 0:399
        rng(seed);
        sg = 0.6 * randn(3, 20);
        d = sg + randn(3, 20, 3);
        s = sg - mean(sg, 2);
        r = psn(d, 'shrinkage', setf(q, 'calibrate_folds', 5));   % these seeds give an unreliable estimate with 5 folds
        if ~strcmp(r.operating_point.source, 'crossval')
            Ds = r.denoiser' * s;
            nfail = nfail + 1;
            worst = max(worst, sum((Ds(:) - s(:)) .^ 2) / sum(s(:) .^ 2));
            if strcmp(r.operating_point.source, 'none')
                assert(r.knob == 0 && max(abs(r.denoiseddata - mean(d, 3)), [], 'all') < 1e-12, 'trial average returned');
            end
        end
    end
    fprintf('tiny datasets: %d of 400 with an unreliable estimate, worst true distortion delivered %.3f\n', nfail, worst);
    assert(nfail >= 1 && worst <= 0.05, 'an unreliable estimate never overshoots the budget');
    % Clean data: the full filter distorts by about 0.1%; it is kept when the estimate is negative, and nearly kept otherwise.
    for seed = 0:9
        [d, s] = simulate(20, 120, 4, 1.0, seed);
        r = psn(d, 'shrinkage', q);
        Ds = r.denoiser' * s;
        assert(r.knob > 0.9 && sum((Ds(:) - s(:)) .^ 2) / sum(s(:) .^ 2) < 0.01, 'clean data keep (nearly) the full filter');
    end
    warning(ww);

    % ---- regressions from the second review ----
    % Exact covariances, half the conditions measured once and half five times: the trial
    % average has noise 0.6 of the signal variance, so the full weight is 1 / 1.6.
    rng(0);
    du = randn(8, 40, 5); du(:, 1:2:end, 2:end) = NaN;
    exact = struct('cSb', eye(8), 'cNb', eye(8));
    ww = warning('off', 'PSN:calibrate');
    r = psn(du, setf(setf(q, 'blend', 1), 'gsn_result', exact));
    warning(ww);
    assert(max(abs(r.denoiser - 0.625 * eye(8)), [], 'all') < 1e-8, 'harmonic-mean trial count');
    assert(abs(r.tradeoff.analytic.noise_left(1) - 0.6) < 1e-12, 'trial-average noise with uneven trials');
    lab = mod(0:119, 5); lab(4) = NaN;
    assert(throws(@() psn(data, setf(q, 'calibrate_folds', lab))), 'NaN fold label raises');
    assert(throws(@() psn(data, setf(q, 'calibrate_folds', nan(1, 120)))), 'all-NaN fold labels raise');
    ww = warning('off', 'all');
    rn = psn(repmat(s, 1, 1, 3), 'shrinkage', q);                    % identical repeats
    warning(ww);
    assert(max(abs(rn.tradeoff.analytic.error_removed)) < 10, 'identical repeats stay bounded');
    % Noiseless data, two folds of very different size with different constant distortions:
    % the stratified jackknife must not respond to the mix of folds.
    sg = randn(6, 82); sg = sg ./ sqrt(sum(sg .^ 2, 1));
    [~, loo] = crossval_terms(repmat(sg, 1, 1, 3) , {{'shrinkage', 'b'}}, @fit_two, [0 0 ones(1, 80)]);
    loo = loo{1};
    se = standard_errors('shrinkage', loo, 1);
    assert(numel(loo) == 2 && se.distortion < 0.02, 'jackknife is stratified by fold');

    % ---- the jackknife uses the point estimate's definition of error removed ----
    tA = struct('p', 0.3, 'q', 0.2, 'n0', 2e-12, 'n1', -1e-12, 'n2', 1e-12);
    tB = struct('p', 0.5, 'q', 0.3, 'n0', 4e-12, 'n1', -2e-12, 'n2', 2e-12);
    point = struct('p', 0.4, 'q', 0.25, 'n0', 5e-13, 'n1', -1e-13, 'n2', 1e-13);       % below the noise floor
    sej = standard_errors('shrinkage', {{tA, tB}}, 1, point);
    assert(abs(sej.error_removed - sej.recovery) < 1e-12, 'replicates use the point definition (not relative)');
    point.n0 = 3e-12; tA.n0 = 0;
    sej = standard_errors('shrinkage', {{tA, tB}}, 1, point);
    assert(isnan(sej.error_removed) && isfinite(sej.recovery), 'relative SE is NaN without replicate noise');

    % ---- the default (SNR shrinkage) and method 'best' ----
    rd = psn(data, q);
    assert(strcmp(rd.method, 'shrinkage') && strcmp(rd.opt_used.basis, 'snr') && isempty(rd.selection), 'default is SNR shrinkage');
    assert(numel(fieldnames(rd.comparison)) == 4, 'default still reports the four');
    rb = psn(data, 'best', q);
    names = fieldnames(rb.selection);
    vals = -inf(size(names));
    for i = 1:numel(names)
        if ~isempty(rb.selection.(names{i})), vals(i) = rb.selection.(names{i}); end
    end
    [~, ib] = max(vals);
    assert(strcmp([rb.opt_used.basis '_' rb.method], names{ib}), 'best uses the best of four');
    assert(isempty(rb.operating_point.budget), 'best has no budget by default');
    alone = psn(data, rb.method, setf(setf(q, 'basis', rb.opt_used.basis), 'distortion', []));
    assert(isequal(alone.denoiseddata, rb.denoiseddata) && isempty(alone.selection), 'best equals that method alone');
    assert(numel(fieldnames(rb.comparison)) == 4, 'comparison has four entries');
    assert(strcmp(psn(data, setf(q, 'compare', false)).method, 'shrinkage'), 'no comparison: shrinkage');
    assert(throws(@() psn(data, 'best', setf(q, 'basis', 'signal'))), 'best with a basis raises');

    % ---- the default output and the fold option ----
    rc = psn(data, 'shrinkage', q);
    assert(strcmp(rc.output, 'crossfit') && isequal(rc.denoiseddata, rc.denoiseddata_crossfit), 'default output is cross-fitted');
    assert(max(abs(rc.denoiseddata_fullfit - (rc.denoiser' * (mean(data, 3) - rc.unit_means) + rc.unit_means)), [], 'all') < 1e-10, 'fullfit is the denoiser applied');
    ro = psn(data, 'shrinkage', setf(q, 'crossfit', false));
    assert(strcmp(ro.output, 'fullfit') && isequal(ro.denoiseddata, rc.denoiseddata_fullfit), 'crossfit = false gives the full fit');
    ra = psn(data, 'shrinkage', setf(q, 'calibrate', 'analytic'));
    assert(strcmp(ra.output, 'fullfit') && isempty(ra.denoiseddata_crossfit), 'no cross-validation: full fit');
    nc = size(data, 2);
    assert(isequal(make_folds(nc, 0.25), mod(0:nc - 1, 4)) && isequal(make_folds(nc, 0.1), mod(0:nc - 1, 10)), 'folds from a proportion');
    rp = psn(data, 'shrinkage', setf(q, 'calibrate_folds', 0.25));
    r4 = psn(data, 'shrinkage', setf(q, 'calibrate_folds', 4));
    assert(isequal(rp.denoiseddata, r4.denoiseddata), 'proportion 0.25 equals 4 folds');
    assert(throws(@() psn(data, 'shrinkage', setf(q, 'calibrate_folds', 0.7))) && throws(@() psn(data, 'shrinkage', setf(q, 'calibrate_folds', 2.5))), 'bad fold values raise');

    % ---- fallbacks, cache, figure ----
    d2 = data; d2(:, 1, 1) = NaN;
    w = warning('off', 'PSN:calibrate');
    r = psn(d2, 'shrinkage', q);
    warning(w);
    assert(strcmp(r.operating_point.source, 'analytic') && ~any(isnan(r.denoiseddata(:))), 'NaN fallback');
    first = psn(data, 'shrinkage', q);
    again = psn(data, 'shrinkage', setf(q, 'gsn_result', first.gsn_result));
    assert(isequal(first.denoiseddata, again.denoiseddata), 'gsn_result cache');
    f = [tempname '.png'];
    psn(data, struct('wantverbose', false, 'figurepath', f));
    psn(data, 'truncation', struct('wantverbose', false, 'figurepath', f));
    assert(exist(f, 'file') == 2, 'figure saved');
    delete(f);

    fprintf('test_psn: all checks passed\n');
end

function fits = fit_two(train)
    if size(train, 2) == 80, g = 0.5; else, g = 0.9; end
    fits.b = struct('V', eye(6), 'Vinv', eye(6), 'Dfull', g * eye(6));
end

function s = setf(s, name, value)
    s.(name) = value;
end

function tf = throws(f)
    tf = false;
    try, f(); catch, tf = true; end
end

function [data, s] = simulate(nunits, nconds, ntrials, noise, seed)
    rng(seed);
    A = randn(nunits, 5) .* linspace(2, 0.5, 5);
    signal = A * randn(5, nconds);
    B = randn(nunits) / sqrt(nunits);
    data = signal + noise * reshape(B * randn(nunits, nconds * ntrials), nunits, nconds, ntrials);
    s = signal - mean(signal, 2);
end

function [data, s] = simulate_hard(seed)
    rng(seed);
    nunits = 30; nconds = 200; ntrials = 3; snr = 0.3;
    [U, ~] = qr(randn(nunits));
    signal = (U .* (1:nunits) .^ -1) * randn(nunits, nconds);
    [B, ~] = qr(randn(nunits));
    B = B .* (1:nunits) .^ -0.5;
    noise = reshape(B * randn(nunits, nconds * ntrials), nunits, nconds, ntrials);
    s = signal - mean(signal, 2);
    noise = noise * sqrt(sum(s(:) .^ 2) / nconds / sum(B(:) .^ 2) / snr);
    data = signal + noise;
end
