
import numpy as np
from functions import z1_function


# Test 1
value_1 = z1_function(0, 0)

# Test 2
value_2 = z1_function(0, 1)

# Test 3
value_3 = z1_function(1, 1)

print("Z1(0, 0) =", value_1)
print("Z1(0, 1) =", value_2)
print("Z1(1, 1) =", value_3)

# چک کردن فیچر های مربوط به ریاضی
assert np.isclose(value_1, 1.0)
assert np.isclose(value_2, np.sin(0.3) / 0.3)
assert np.isclose(
    value_3,
    (np.sin(0.3) / 0.3) ** 2
)

print("\nAll tests passed successfully!")
