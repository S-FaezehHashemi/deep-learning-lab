
import numpy as np


def z1_function(x, y, a=1, b=2):
    """
    Calculate the Z1 function.

    Z1(x,y) = sinc(0.1*(a+b)*x) * sinc(0.1*(a+b)*y)

    Parameters
    ----------
    x : float or numpy.ndarray
        First input variable.
    y : float or numpy.ndarray
        Second input variable.
    a : int or float
        First student parameter.
    b : int or float
        Second student parameter.

    Returns
    -------
    float or numpy.ndarray
        Function output.
    """

    coefficient = 0.1 * (a + b)

    # np.sinc(u) = sin(pi*u) / (pi*u)
    # مدیریت کردن  u=0

    z_x = np.sinc(coefficient * np.asarray(x) / np.pi)
    z_y = np.sinc(coefficient * np.asarray(y) / np.pi)

    return z_x * z_y
