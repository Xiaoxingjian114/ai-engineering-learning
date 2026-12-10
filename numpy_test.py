import numpy as np

numbers = np.array([2, 4, 6, 8, 10])

print("Numbers:", numbers)
print("Average:", np.mean(numbers))
print("Sum:", np.sum(numbers))

matrix = np.array([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

print("Matrix:")
print(matrix)

print("Shape:")
print(matrix.shape)

import numpy as np

scalar = np.array(5)

vector = np.array([1, 2, 3])

matrix = np.array([
    [1, 2],
    [3, 4]
])

tensor_3d = np.array([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])

print("Scalar:", scalar.ndim)
print("Vector:", vector.ndim)
print("Matrix:", matrix.ndim)
print("3D Tensor:", tensor_3d.ndim)
