
import numpy as np


def signed_power(x, exponent):
    """
    Real-valued signed power:
    sign(x) * abs(x) ** exponent
    """
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.abs(x) ** exponent


def z2_function(x, y, u, a=1, b=2):
    """
    Calculate the Z2 function using signed powers.

    Z2 = (1 + signed_power(x, 0.5*(a+b))
           + y**2
           + signed_power(u, 1.5*(a+b)))**2
    """

    exponent_x = 0.5 * (a + b)
    exponent_u = 1.5 * (a + b)

    term_x = signed_power(x, exponent_x)
    term_y = np.asarray(y, dtype=float) ** 2
    term_u = signed_power(u, exponent_u)

    return (1 + term_x + term_y + term_u) ** 2
