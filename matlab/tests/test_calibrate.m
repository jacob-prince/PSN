function test_calibrate()
% TEST_CALIBRATE  calibrate='crossval': meeting a requested signal-variance budget (MATLAB).
%
%   Mirrors tests/test_calibrate.py.

    here = fileparts(mfilename('fullpath'));
    addpath(genpath(fileparts(here)));                % psn + all utilities subfolders
    q = struct('wantfig', 0, 'wantverbose', 0);

    % ---- knob rule ----
    assert(knob_for_budget('truncation', [1; .5; .2; .04; 0], .05) == 3, 'truncation walks from full');
    assert(knob_for_budget('truncation', [1; .5; .01; .2; 0], .05) == 4, 'stops at first exceedance');
    c = .8; o = .7;
    a = knob_for_budget('wiener', [c, o], .1, 'variance');
    assert(abs(wiener_lost(a, c, o, 'variance') - .1) < 1e-10, 'wiener variance closed form');
    a = knob_for_budget('wiener', [c, o], .01, 'bias');
    assert(abs(wiener_lost(a, c, o, 'bias') - .01) < 1e-10, 'wiener bias closed form');
    assert(knob_for_budget('wiener', [c, o], .9, 'variance') == 1, 'budget above full filter -> a = 1');

    % ---- estimator ----
    [data, S] = simulate(20, 120, 4, 1.0, 0);
    cv = crossval_signal_lost(data, 'truncation', struct(), 5, 0);
    assert(numel(cv.lost) == 21 && abs(cv.lost(1) - 1) < 1e-12 && abs(cv.lost(end)) < 1e-12, 'truncation shape/ends');
    allc = sort([cv.folds{:}]);
    assert(isequal(allc, 1:120), 'every condition held out once');
    cw = crossval_signal_lost(data, 'wiener', struct(), 5, 0);
    assert(cw.cross > 0 && cw.cross <= 1 && cw.out > 0 && cw.out <= 1, 'wiener terms in range');
    assert(throws(@() crossval_signal_lost(data(:, :, 1), 'truncation')), '1 trial rejected');
    d2 = data; d2(1, 1, 1) = NaN;
    assert(throws(@() crossval_signal_lost(d2, 'truncation')), 'NaNs rejected');
    assert(throws(@() crossval_signal_lost(data, 'truncation', struct(), 70)), 'too many folds rejected');

    % ---- psn(): defaults unchanged, knob from the estimate, full-data denoiser ----
    r0 = psn(data, q);
    assert(strcmp(r0.opt_used.calibrate, 'analytic') && isempty(r0.signal_lost.budget), 'default: no budget');
    r1 = psn(data, setfield(q, 'calibrate', 'crossval'));                         %#ok<SFLD>
    assert(isequal(r0.denoiser, r1.denoiser) && isempty(r1.signal_lost.variance.crossval), 'crossval ignored without budget');
    o = q; o.criterion = 'variance'; o.variance_threshold = .95; o.calibrate = 'crossval';
    r = psn(data, o);
    sl = r.signal_lost;
    assert(abs(sl.budget - .05) < 1e-12 && strcmp(sl.calibrate, 'crossval') && sl.variance.crossval <= .05 + 1e-12, 'meets budget on its estimate');
    K = r.best_threshold; B = r.fullbasis;
    assert(norm(r.denoiser - B(:, 1:K) * B(:, 1:K)', 'fro') < 1e-10, 'denoiser is the full-data fit at K');
    g = r.gsn_result; [V, L] = eig((g.cSb + g.cSb') / 2); [lam, ix] = sort(diag(L), 'descend');
    g.eigvecs_signal = V(:, ix); g.eigvals_signal = lam;                          % cached full-data basis
    rc = psn(data, setfield(o, 'gsn_result', g));                                 %#ok<SFLD>
    assert(abs(rc.signal_lost.variance.crossval - sl.variance.crossval) < 1e-12 && rc.best_threshold == K, 'fold fits ignore cached eigvecs');

    % ---- Wiener budget ----
    w = psn(data, 'wiener', q);
    assert(isempty(w.wiener_blend) && isempty(w.signal_lost.budget), 'full Wiener: no budget');
    for cal = {'analytic', 'crossval'}
        ow = q; ow.variance_threshold = .95; ow.calibrate = cal{1};
        rw = psn(data, 'wiener', ow);
        wb = rw.wiener_blend;
        assert(wb.a > 0 && wb.a <= 1, 'blend a in (0, 1]');
        Dw = w.denoiser'; Da = (1 - wb.a) * eye(20) + wb.a * Dw;
        assert(norm(rw.denoiser' - Da, 'fro') < 1e-10, 'shrunk filter applied');
        if strcmp(cal{1}, 'crossval'), est = rw.signal_lost.variance.crossval; else, est = rw.signal_lost.variance.analytic; end
        assert(est <= .05 + 1e-9, 'Wiener meets budget on its estimate');
    end
    ob = q; ob.variance_threshold = .99; ob.budget_metric = 'bias'; ob.calibrate = 'crossval';
    rb = psn(data, 'wiener', ob);
    assert(rb.signal_lost.bias.crossval <= .01 + 1e-9 && strcmp(rb.signal_lost.metric, 'bias'), 'bias budget');

    % ---- unsupported requests and option validation ----
    oh = o; oh.threshold_method = 'hybrid';
    assert(throws(@() psn(data, oh)), 'hybrid rejected');
    op = o; op.basis = 'pca';
    assert(throws(@() psn(data, op)), 'pca basis rejected');
    assert(throws(@() psn(data, setfield(q, 'calibrate', 'grid'))), 'bad calibrate');          %#ok<SFLD>
    assert(throws(@() psn(data, setfield(q, 'budget_metric', 'mse'))), 'bad budget_metric');   %#ok<SFLD>
    assert(throws(@() psn(data, setfield(q, 'calibrate_folds', 1))), 'bad calibrate_folds');   %#ok<SFLD>

    % ---- delivered loss across datasets: closer to the budget with crossval (high-dimensional signal,
    %      where the analytic estimate overshoots) ----
    got = zeros(8, 2); gw = zeros(8, 1);
    for s = 1:8
        [d, St] = simulate(20, 150, 3, 0.3, 10 + s, 16);
        Sc = St - mean(St, 2);
        for i = 1:2
            oo = q; oo.criterion = 'variance'; oo.variance_threshold = .95;
            if i == 1, oo.calibrate = 'crossval'; end
            rr = psn(d, oo);
            got(s, i) = norm((rr.denoiser' - eye(20)) * Sc, 'fro') ^ 2 / norm(Sc, 'fro') ^ 2;
        end
        [d, St] = simulate(20, 150, 3, 0.5, 30 + s);
        Sc = St - mean(St, 2);
        ow = q; ow.variance_threshold = .90; ow.calibrate = 'crossval';
        rw = psn(d, 'wiener', ow);
        gw(s) = 1 - norm(rw.denoiser' * Sc, 'fro') ^ 2 / norm(Sc, 'fro') ^ 2;
    end
    fprintf('delivered at a 5%% budget: crossval %.4f, analytic %.4f; Wiener at 10%%: %.4f\n', mean(got(:, 1)), mean(got(:, 2)), mean(gw));
    assert(abs(mean(got(:, 1)) - .05) < abs(mean(got(:, 2)) - .05), 'crossval delivers the budget more accurately than analytic');
    assert(abs(mean(gw) - .10) < .03, 'Wiener variance budget delivered on average');

    fprintf('test_calibrate: all checks passed\n');
end

function [data, S] = simulate(nunits, nconds, ntrials, snr, seed, rank)
% Low-rank signal plus correlated noise.
    if nargin < 6, rank = 6; end
    rs = RandStream('mt19937ar', 'Seed', seed);
    [U, ~] = qr(randn(rs, nunits));
    sd = linspace(3, .5, rank)';
    S = U(:, 1:rank) * (randn(rs, rank, nconds) .* sd);
    L = randn(rs, nunits) / sqrt(nunits) + eye(nunits);
    noise = reshape(L * reshape(randn(rs, nunits, nconds * ntrials), nunits, []), nunits, nconds, ntrials);
    nv = sum(var(reshape(permute(noise, [2 3 1]), [], nunits), 1));
    noise = noise * sqrt((sum(var(S, 1, 2)) / snr) / nv);
    data = S + noise;
end

function tf = throws(f)
    try
        f(); tf = false;
    catch
        tf = true;
    end
end
