# Try to import GSN, provide fallback if not available
try:
    from gsn.perform_gsn import perform_gsn as gsn_perform_gsn
    _GSN_AVAILABLE = True
except ImportError:
    _GSN_AVAILABLE = False
    def gsn_perform_gsn(data, opt=None):
        raise ImportError("GSN package not installed. Please install with: pip install git+https://github.com/cvnlab/GSN.git")

def perform_gsn(data, opt=None):
    """
    Perform Generative Signal and Noise (GSN) analysis on neural data using the external GSN package.
    
    This function is a wrapper around the cvnlab/GSN package that computes signal and noise 
    covariance matrices from neural response data.
    
    Parameters:
    -----------
    data : ndarray
        Neural response data, shape (nunits, nconds, ntrials)
    opt : dict, optional
        Options dictionary to pass to the GSN algorithm
        
    Returns:
    --------
    dict with fields:
        'cSb' : ndarray
            Signal covariance matrix, shape (nunits, nunits)
        'cNb' : ndarray  
            Noise covariance matrix, shape (nunits, nunits)
    """
    if not _GSN_AVAILABLE:
        raise ImportError("GSN package not installed. Please install with: pip install git+https://github.com/cvnlab/GSN.git")

    if opt is None:
        opt = {}

    # Route through the installed gsn package - the single source of truth
    # for GSN. PSN does not vendor its own copy of the estimator.
    return gsn_perform_gsn(data, opt)
