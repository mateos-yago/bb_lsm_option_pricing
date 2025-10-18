import numpy as np
from numpy.polynomial.laguerre import lagval

def generate_laguerre_regressor_variables(x, degrees):
    """
    Generate Laguerre polynomial regressor variables evaluated at x.

    Parameters
    ----------
    x : 1D np.ndarray
        Input values.
    degrees : int
        Max degree of Laguerre polynomials to include.

    Returns
    -------
    ndarray
        Matrix of shape (len(x), degrees) where column j is L_j(x).
    """
    degrees +=1
    # Construct coefficient matrix: ach row selects one polynomial
    coeffs = np.eye(degrees)
    # Evaluate all polynomials at once using lagval broadcasting
    return lagval(x, coeffs).T