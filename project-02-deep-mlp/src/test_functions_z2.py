
import numpy as np
from functions_z2 import z2_function, signed_power

# تست توان علامت دار
assert np.isclose(signed_power(4, 1.5), 8.0)
assert np.isclose(signed_power(-4, 1.5), -8.0)
assert np.isclose(signed_power(0, 4.5), 0.0)

# تست تابع z2
v1 = z2_function(0, 0, 0)
v2 = z2_function(1, 1, 1)
v3 = z2_function(-1, 1, -1)

print("Z2(0, 0, 0) =", v1)
print("Z2(1, 1, 1) =", v2)
print("Z2(-1, 1, -1) =", v3)

assert np.isclose(v1, 1.0)
assert np.isclose(v2, 16.0)
assert np.isclose(v3, 0.0)

print("\nAll Z2 tests passed.")
