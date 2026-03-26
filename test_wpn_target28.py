"""
Test WPN implementation with target=28 example
"""

import numpy as np
import sys
sys.path.insert(0, '/home/josue/Documents/Informática/Programação/Linguagens de programação/Python - My files/Utils/Math/binary_search')

from math_toolkit.binary_search.combinatorial import WeightCombinationSearch

# Test parameters from documentation
coefficients = [-7, -12, 5, -1, 10, 5, 23, 6, 9, 14]
target = 28
tolerance = 1

print("=" * 80)
print("TEST: Target=28 Example from Documentation")
print("=" * 80)
print(f"\nCoefficients: {coefficients}")
print(f"Target: {target}")
print(f"Tolerance: {tolerance}")

# Test with filtering enabled
wcs = WeightCombinationSearch(
    index_filtering=True,
    max_iter=32,
    tolerance=tolerance,
    verbose=True
)

print("\n" + "=" * 80)
print("RUNNING OPTIMIZATION")
print("=" * 80 + "\n")

weights = wcs.find_optimal_weights(coefficients, target)

print("\n" + "=" * 80)
print("RESULTS")
print("=" * 80)
print(f"\nFinal weights: {weights}")

# Calculate final result using the WPN formula
# For final result, we need to calculate with W values
final_result = np.sum(np.array(coefficients) * weights)
print(f"Final result (simple sum): {final_result:.4f}")
print(f"Target: {target}")
print(f"Error: {abs(final_result - target):.4f}")

# Show selected coefficients
selected_indices = [i for i, w in enumerate(weights) if abs(w) > 1e-10]
print(f"\nSelected indices: {selected_indices}")
print(f"Selected weights: {[weights[i] for i in selected_indices]}")
print(f"Selected coefficients: {[coefficients[i] for i in selected_indices]}")

# Manual verification
print("\n" + "=" * 80)
print("MANUAL VERIFICATION")
print("=" * 80)
manual_sum = sum(coefficients[i] * weights[i] for i in range(len(coefficients)))
print(f"Manual calculation: {manual_sum:.4f}")

print("\nExpected from documentation:")
print("  Weights: [0, 1, 0, 0, -1, 0.5, 0, 0, 1, 1]")
print("  Result: -7*1 + 5*(-1) + 6*0.5 + 14*1 + 23*1 = 28")
