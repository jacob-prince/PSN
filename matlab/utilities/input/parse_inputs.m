function [data, method, opt] = parse_inputs(varargin)
% PARSE_INPUTS  Parse psn(data), psn(data, method), psn(data, opt), psn(data, method, opt).
%
% Returns the data, the method and the options struct with defaults filled in and
% validated. opt.method, if present, overrides the method argument.

    if nargin < 1
        error('PSN requires at least one input argument (data)');
    end
    if nargin > 3
        error('PSN takes at most three arguments: data, method, opt');
    end
    data = varargin{1};
    rest = varargin(2:end);
    method = 'shrinkage';
    if ~isempty(rest) && (ischar(rest{1}) || isstring(rest{1}))
        method = lower(char(rest{1}));
        rest(1) = [];
    end
    user = struct();
    if ~isempty(rest)
        if ~isstruct(rest{1}) || numel(rest) > 1
            error('After data, PSN takes a method string and/or an options struct');
        end
        user = rest{1};
    end
    if isfield(user, 'method')
        method = user.method;
        user = rmfield(user, 'method');
    end

    if ~ismember(method, {'shrinkage', 'truncation'})
        error(['Unknown method ''%s''. PSN methods are ''shrinkage'' and ''truncation'' ' ...
               '(the modes of versions before 0.3 were removed).'], method);
    end
    opt = struct('basis', [], 'distortion', 0.05, 'distortion_metric', 'total', ...
                 'calibrate', 'crossval', 'calibrate_folds', 5, 'compare', [], 'blend', [], 'ndims', [], ...
                 'gsn_result', [], 'gsn_args', struct(), 'wantfig', true, ...
                 'figurepath', [], 'wantverbose', true);
    unknown = setdiff(fieldnames(user), fieldnames(opt));
    if ~isempty(unknown)
        error('Unknown option(s): %s. Valid options: %s.', strjoin(sort(unknown)', ', '), ...
              strjoin(fieldnames(opt)', ', '));
    end
    names = fieldnames(user);
    for i = 1:numel(names)
        opt.(names{i}) = user.(names{i});
    end

    if isempty(opt.basis)
        if strcmp(method, 'shrinkage'), opt.basis = 'snr'; else, opt.basis = 'signal'; end
    end
    if ischar(opt.basis) || isstring(opt.basis)
        opt.basis = char(opt.basis);
        if ~ismember(opt.basis, {'signal', 'snr'})
            error('basis must be ''signal'', ''snr'' or a [nunits x d] matrix');
        end
    elseif ~isnumeric(opt.basis) || ~ismatrix(opt.basis)
        error('basis must be ''signal'', ''snr'' or a [nunits x d] matrix');
    end
    d = opt.distortion;
    if ~isempty(d) && (~isnumeric(d) || ~isscalar(d) || isnan(d) || d < 0)
        error('distortion must be a non-negative number, or [] for no budget');
    end
    if ~ismember(opt.distortion_metric, {'total', 'tuning'})
        error('distortion_metric must be ''total'' or ''tuning''');
    end
    if ~ismember(opt.calibrate, {'crossval', 'analytic'})
        error('calibrate must be ''crossval'' or ''analytic''');
    end
    f = opt.calibrate_folds;
    if isscalar(f) && (f ~= floor(f) || f < 2)
        error('calibrate_folds must be an integer >= 2 or a vector of fold labels');
    end
    if ~isempty(opt.compare) && ~(isscalar(opt.compare) && (islogical(opt.compare) || isnumeric(opt.compare)))
        error('compare must be true, false or []');
    end
    if ~isempty(opt.blend)
        if ~strcmp(method, 'shrinkage')
            error('blend applies to method ''shrinkage''; use ndims for ''truncation''');
        end
        if opt.blend < 0 || opt.blend > 1
            error('blend must be in [0, 1]');
        end
    end
    if ~isempty(opt.ndims)
        if ~strcmp(method, 'truncation')
            error('ndims applies to method ''truncation''; use blend for ''shrinkage''');
        end
        if opt.ndims ~= floor(opt.ndims) || opt.ndims < 0
            error('ndims must be a non-negative integer');
        end
    end
    if isempty(opt.gsn_args), opt.gsn_args = struct(); end
end
