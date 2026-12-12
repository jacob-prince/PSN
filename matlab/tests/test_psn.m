function test_psn()
% TEST_PSN  Tests of psn.m: two methods, two bases, one signal distortion budget.
%
% Mirrors the core of tests/test_psn.py. Numerical agreement with Python is checked
% separately by tests/test_matlab_equivalence.py.

    addpath(fileparts(fileparts(mfilename('fullpath'))));
    q = struct('wantfig', false, 'wantverbose', false);
    [data, s] = simulate(20, 120, 4, 1.0, 0);

    % ---- API ----
    r = psn(data, q);
    assert(strcmp(r.method, 'shrinkage') && strcmp(r.opt_used.basis, 'generalized'));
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
        for basis = {'generalized', 'signal'}
            r = psn(data, method{1}, setf(q, 'basis', basis{1}));
            D = (r.fullbasis .* r.weights') * r.fullbasis_dual;
            assert(max(abs(r.denoiser' - D), [], 'all') < 1e-8, 'denoiser = basis x weights x dual');
            m = r.unit_means;
            assert(max(abs(r.denoiseddata - (r.denoiser' * (mean(data, 3) - m) + m)), [], 'all') < 1e-12);
        end
    end
    r = psn(data, setf(q, 'distortion', []));
    g = r.gsn_result;
    wiener = g.cSb / (g.cSb + g.cNb / size(data, 3));
    assert(r.knob == 1 && max(abs(r.denoiser' - wiener), [], 'all') < 1e-6, 'full filter is Wiener');
    r = psn(data, 'truncation', setf(setf(q, 'basis', 'generalized'), 'ndims', 3));
    D = r.denoiser';
    assert(max(abs(D * D - D), [], 'all') < 1e-8, 'generalized truncation is a projection');
    V = psn(data, 'truncation', q).fullbasis;
    assert(max(abs(V' * V - eye(size(V, 2))), [], 'all') < 1e-10, 'signal basis orthonormal');

    % ---- the knob ----
    r = psn(data, setf(q, 'blend', 0.3));
    full = psn(data, setf(q, 'blend', 1)).denoiser;
    assert(max(abs(r.denoiser - (0.7 * eye(20) + 0.3 * full)), [], 'all') < 1e-12, 'blend');
    t.p = 0.3; t.q = 0.35; t.n0 = 1; t.n1 = 0; t.n2 = 0;
    a = knob_for_budget('shrinkage', t, 0.05, 'total');
    assert(abs(tradeoff_curves('shrinkage', t, a).distortion - 0.05) < 1e-12, 'total closed form');
    a = knob_for_budget('shrinkage', t, 0.05, 'tuning');
    assert(abs(tradeoff_curves('shrinkage', t, a).tuning - 0.05) < 1e-12, 'tuning closed form');
    c = [0; .5; .8; .96; 1];
    assert(knob_for_budget('truncation', struct('c', c, 'o', c, 'noise', 0 * c, 'n0', 1), 0.05) == 3);
    noisy = simulate(20, 150, 3, 3.0, 0);
    k = arrayfun(@(d) psn(noisy, setf(q, 'distortion', d)).knob, [1e-5 1e-3 0.05]);
    assert(k(1) <= k(2) && k(2) <= k(3) && k(1) < k(3), 'tighter budget denoises less');

    % ---- the estimates ----
    tr = psn(data, q).tradeoff;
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

    % ---- fallbacks, cache, figure ----
    d2 = data; d2(:, 1, 1) = NaN;
    w = warning('off', 'PSN:calibrate');
    r = psn(d2, q);
    warning(w);
    assert(strcmp(r.operating_point.source, 'analytic') && ~any(isnan(r.denoiseddata(:))), 'NaN fallback');
    first = psn(data, q);
    again = psn(data, setf(q, 'gsn_result', first.gsn_result));
    assert(isequal(first.denoiseddata, again.denoiseddata), 'gsn_result cache');
    f = [tempname '.png'];
    psn(data, struct('wantverbose', false, 'figurepath', f));
    psn(data, 'truncation', struct('wantverbose', false, 'figurepath', f));
    assert(exist(f, 'file') == 2, 'figure saved');
    delete(f);

    fprintf('test_psn: all checks passed\n');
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
