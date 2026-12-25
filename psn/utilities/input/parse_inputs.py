"""Input parsing and option defaults for PSN."""

import numpy as np

METHODS = ('shrinkage', 'truncation', 'best')

DEFAULTS = {
    'basis': None,                 # 'snr' for shrinkage, 'signal' for truncation
    'distortion': 0.05,
    'distortion_metric': 'total',
    'calibrate': 'crossval',
    'calibrate_folds': 20,
    'crossfit': True,
    'compare': None,               # True up to COMPARE_NUNITS units, False above
    'blend': None,
    'ndims': None,
    'gsn_result': None,
    'gsn_args': None,
    'device': 'cpu',
    'wantfig': True,
    'figurepath': None,
    'wantverbose': True,
}


def parse_inputs(*args, **kwargs):
    """Parse psn(data), psn(data, method), psn(data, opt), psn(data, method, opt) and
    keyword options (which override the options dict). Returns data, method and the
    options with defaults filled in and validated."""
    if len(args) < 1:
        raise ValueError('PSN requires at least one input argument (data)')
    if len(args) > 3:
        raise ValueError('PSN takes at most three positional arguments: data, method, opt')
    data, rest = args[0], list(args[1:])
    method = None
    if rest and isinstance(rest[0], str):
        method = rest.pop(0).lower()
    opt = {}
    if rest:
        if not isinstance(rest[0], dict) or len(rest) > 1:
            raise ValueError('After data, PSN takes a method string and/or an options dict')
        opt = dict(rest[0])
    if kwargs.get('opt') is not None:
        if not isinstance(kwargs['opt'], dict):
            raise ValueError("The 'opt' keyword argument must be a dict of options.")
        opt.update(kwargs['opt'])
    opt.update({k: v for k, v in kwargs.items() if k != 'opt'})
    method = opt.pop('method', method)
    direct = [k for k in ('basis', 'blend', 'ndims') if opt.get(k) is not None]
    if method is None:                 # SNR shrinkage; 'best' must be asked for
        method = 'shrinkage'
    if method == 'wiener':             # SNR shrinkage at the blend with the best estimated recovery
        if opt.get('basis') not in (None, 'snr'):
            raise ValueError("method 'wiener' uses the SNR basis; remove basis or use 'shrinkage'")
        method = 'shrinkage'
        opt['basis'] = 'snr'
        opt.setdefault('distortion', None)

    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}. PSN methods are 'shrinkage', "
                         f"'truncation', 'best' and 'wiener' (the other modes of versions before 0.3 were removed).")
    unknown = sorted(set(opt) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown option(s): {', '.join(unknown)}. Valid options: "
                         f"{', '.join(DEFAULTS)}.")
    if method == 'best' and 'distortion' not in opt:
        opt['distortion'] = None       # 'best' maximizes estimated recovery; a budget must be asked for
    opt = {**DEFAULTS, **opt}

    if method == 'best' and direct:
        raise ValueError(f"method 'best' chooses the basis and the knob; remove {', '.join(direct)} "
                         f"or name a method")
    if opt['basis'] is None and method != 'best':
        opt['basis'] = 'snr' if method == 'shrinkage' else 'signal'
    if opt['basis'] is None:
        pass
    elif isinstance(opt['basis'], str):
        if opt['basis'] not in ('signal', 'snr'):
            raise ValueError("basis must be 'signal', 'snr' or a [nunits x d] matrix")
    elif np.ndim(opt['basis']) != 2:
        raise ValueError("basis must be 'signal', 'snr' or a [nunits x d] matrix")
    d = opt['distortion']
    if d is not None and (isinstance(d, (bool, str)) or np.isnan(d) or d < 0):
        raise ValueError('distortion must be a non-negative number, or None for no budget')
    if opt['distortion_metric'] not in ('total', 'tuning'):
        raise ValueError("distortion_metric must be 'total' or 'tuning'")
    if opt['calibrate'] not in ('crossval', 'analytic'):
        raise ValueError("calibrate must be 'crossval' or 'analytic'")
    f = opt['calibrate_folds']
    if np.ndim(f) == 0 and (isinstance(f, bool) or not ((0 < f <= 0.5) or (f >= 2 and f == int(f)))):
        raise ValueError('calibrate_folds must be a number of folds (integer >= 2), a proportion of '
                         'conditions per fold (0 < p <= 0.5) or a vector of fold labels')
    if not isinstance(opt['crossfit'], (bool, np.bool_)):
        raise ValueError('crossfit must be True or False')
    if opt['compare'] is not None and not isinstance(opt['compare'], (bool, np.bool_)):
        raise ValueError('compare must be True, False or None')
    if opt['blend'] is not None:
        if method != 'shrinkage':
            raise ValueError("blend applies to method 'shrinkage'; use ndims for 'truncation'")
        if not 0 <= opt['blend'] <= 1:
            raise ValueError('blend must be in [0, 1]')
    if opt['ndims'] is not None:
        if method != 'truncation':
            raise ValueError("ndims applies to method 'truncation'; use blend for 'shrinkage'")
        if opt['ndims'] != int(opt['ndims']) or opt['ndims'] < 0:
            raise ValueError('ndims must be a non-negative integer')
    return data, method, opt
