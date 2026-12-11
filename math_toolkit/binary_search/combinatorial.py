"""
Combinatorial weight search with binary refinement.

This module implements WeightCombinationSearch, which finds optimal weights
for linear combinations using exhaustive truth table search combined with
binary refinement via Weighted Possibility Number (WPN).

Two experimental update modes are supported: A (accumulate) and B (replace).
Mode A seeds weights from the first truth table, then preserves zeros by default.
Optional late initialization is explicitly opt-in.
The same candidate transformation is used for evaluation and committing.
Search is heuristic across WPN cycles; convergence is not guaranteed.
"""

import numpy as np
import itertools
import logging
import multiprocessing as mp
from multiprocessing import Pool, Manager, Lock, Event
from typing import Tuple, List, Dict, Optional, Union, TYPE_CHECKING
import warnings
from .wpn_controller import WPNController

# Optional pandas for DataFrame support
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    pd = None  # type: ignore
    HAS_PANDAS = False

# Optional Numba for JIT compilation
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    # Fallback: no-op decorator
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
    HAS_NUMBA = False

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================================
# NUMBA-OPTIMIZED CALCULATION FUNCTIONS
# ============================================================================

@njit(cache=True)
def _calculate_result_numba(coefficients, weights, combo, wpn, filtered_mask,
                            accumulate, initializing=False,
                            late_initialization=False, late_initialization_base=1.0):
    """Candidate dot product, using precisely the chosen weight update policy."""
    result = 0.0
    for i in range(len(coefficients)):
        next_weight = weights[i]
        if filtered_mask[i]:
            if accumulate:
                # First cycle bootstraps a binary truth-table from zero.
                # Afterward, a zero weight is absorbing by default.
                if combo[i]:
                    if initializing:
                        next_weight = wpn
                    elif weights[i] != 0.0:
                        next_weight = weights[i] * wpn
                    elif late_initialization:
                        next_weight = late_initialization_base * wpn
            else:
                # Mode B: bit=1 overwrites; bit=0 zeros only active indices.
                next_weight = wpn if combo[i] else 0.0
        result += coefficients[i] * next_weight
    return result


# ============================================================================
# INDEX FILTERING FUNCTIONS (UPDATED FORMULAS v2.0)
# ============================================================================

def _selecionador_absoluto(x, a, b, c, d, j, k, l, m, n, w):
    """
    Core sine-wave selector function for index filtering.
    
    Formula: ((a-m)/2) * (sin(π*n*(((j-w)/(2*c))*(|x-b+c*k| - |x-b-c*(1-k)| + c) 
             + w + π*((l*(2/π) - (1/π))/2))) + 1) + d + m
    
    This function generates smooth transitions from extremes to middle based
    on the step parameter, which reflects proximity to target.
    
    Args:
        x: Input value (typically the step parameter)
        a, b, c, d: Amplitude and position controls
        j, k, l, m, n, w: Wave shaping parameters
        
    Returns:
        Calculated selector value
    """
    import math
    
    # Inner absolute value term
    inner_abs = abs(x - b + c*k) - abs(x - b - c*(1-k)) + c
    
    # Fraction term
    fraction = (j - w) / (2 * c)
    
    # Constant offset term
    l_term = l * (2/math.pi) - (1/math.pi)
    constant_offset = math.pi * (l_term / 2)
    
    # Sine input
    sine_input = math.pi * n * (fraction * inner_abs + w + constant_offset)
    
    # Calculate result
    sine_value = math.sin(sine_input)
    amplitude = (a - m) / 2
    result = amplitude * (sine_value + 1) + d + m
    
    return result


def _positive_numbers(x, a, b, c, d, j, k, l, m, n, w):
    """Alias for _selecionador_absoluto (used in limit calculations)"""
    return _selecionador_absoluto(x, a, b, c, d, j, k, l, m, n, w)


def _calculate_index_filtered(target, result, tq):
    """
    Calculate which coefficient indices to optimize based on proximity to target.
    
    Uses sine-wave-based mathematical formulas to dynamically select indices:
    - Far from target (low %) → extremes (both ends of sorted array)
    - Close to target (high %) → middle (center of sorted array)
    
    Formula version: 2.0 (updated to prevent out-of-range indices)
    
    Args:
        target: Target value to reach
        result: Current result value
        tq: Terms quantity (number of coefficients)
        
    Returns:
        list: Indices to include in optimization (may be empty, may contain negatives)
    """
    import math
    
    # Calculate proximity percentage
    diff_res = abs(target - result)
    percentage = 1 - (diff_res / abs(target)) if target != 0 else 0.0
    
    # Binary selector (protection for extreme divergence)
    selector = math.ceil(0.5 * (abs(percentage) - abs(percentage - 1) + 1))
    step = selector * percentage
    
    # Calculate limits using UPDATED formulas (v2.0)
    c_val = 1 + tq/(tq+1)
    
    # Upper limit: a=tq-1 (prevents out-of-range), m=tq/2
    upper_limit_val = _positive_numbers(step, tq-1, 0, 1, 0, 1, 0, 1, tq/2, 1, 0)
    
    # Lower limit: unchanged
    lower_limit_val = _positive_numbers(step, (tq-1)/2, 0, 1, 0, 1, 0, 2, 0, 1, 0)
    
    # Upper subtraction limit: a=tq-1, d=(tq-1)/2
    upper_sub_val = _positive_numbers(step, tq-1, -1, c_val, (tq-1)/2, 1, 0, 1, 0, 1, 0)
    
    # Lower subtraction limit: unchanged
    lower_sub_val = _positive_numbers(step, tq, -1, c_val, -tq/2, 1, 0, 0, 0, 1, 0)
    
    # Generate sequences
    start_add = math.floor(lower_limit_val)
    end_add = math.ceil(upper_limit_val)
    add_numbers = list(range(start_add, end_add + 1))
    
    start_sub = math.ceil(lower_sub_val) + 1
    end_sub = math.floor(upper_sub_val) - 1
    substract_numbers = list(range(start_sub, end_sub + 1)) if start_sub <= end_sub else []
    
    # Remove subtraction from addition
    index_filtered = [x for x in add_numbers if x not in substract_numbers]
    
    return index_filtered


# ============================================================================
# MAIN CLASS
# ============================================================================

class WeightCombinationSearch:
    """
    Find optimal weights using combinatorial search with binary refinement.
    
    Uses truth table to test 2^N combinations, including the zero mask.
    then applies binary search via Weighted Possibility Number (WPN) to 
    converge on best solution.
    
    Algorithm:
    1. Test all 2^N combinations, beginning with the all-zero mask
    2. Find winner (minimum absolute difference)
    3. Update weights based on winner combo
    4. Adjust WPN based on conditional differences
    5. Repeat until convergence or max iterations
    
    Scalability:
    - Works with ANY number of parameters (2, 3, 6, 10, 20+)
    - Complexity: O(max_iter × 2^N) where N = number of parameters
    - Performance guide:
      * Fast (< 1s): 2-7 parameters (up to 127 combinations/cycle)
      * Good (few seconds): 8-10 parameters (up to 1,023 combinations/cycle)
      * Slow (minutes): 11-15 parameters (up to 32,767 combinations/cycle)
      * Not recommended: 16+ parameters (exponential explosion)
    - For many parameters (>10), consider gradient-based methods instead
      (BinaryRateOptimizer, AdamW)
    
    Example:
        >>> # 3 parameters (fast)
        >>> search = WeightCombinationSearch(tolerance=2, max_iter=50)
        >>> weights = search.find_optimal_weights([15, 47, -12], target=28)
        >>> print(f"Optimal weights: {weights}")
        Optimal weights: [0.5, 0.5, 0.125]
        
        >>> # 6 parameters (still fast)
        >>> weights = search.find_optimal_weights([15, 47, -12, 123, 56, 10], target=28)
        >>> # Works! Returns optimal weights for all 6 parameters
    """
    
    def __init__(self, 
                 tolerance: float = 1e-9,
                 max_iter: int = 32,
                 initial_wpn: float = 1.0,
                 wpn_bounds: Tuple[float, float] = (-np.inf, np.inf),
                 verbose: bool = False,
                 early_stopping: bool = True,
                 adaptive_sampling: bool = True,
                 sampling_threshold: int = 12,
                 sample_size: int = 10000,
                 sampling_strategy: str = 'importance',
                 use_numba: bool = True,
                 parallel: bool = True,
                 n_jobs: int = -1,
                 index_filtering: bool = False,
                 weight_mode: str = "A",
                 late_initialization: bool = False,
                 late_initialization_base: float = 1.0,
                 allow_negative_wpn: bool = False,
                 wpn_strategy: str = "progressive",
                 min_factor_abs: float = 2.0**-40,
                 max_factor_abs: float = 2.0**40,
                 bisection_steps: int = 56,
                 geometric_steps: int = 18,
                 return_truth_table: bool = False,
                 truth_table_format: str = 'dataframe',
                 truth_table_path: str = 'truth_table.csv'):
        """
        Initialize WeightCombinationSearch.
        
        Args:
            tolerance: Stop when |result - target| ≤ tolerance. Default: 1e-9
            max_iter: Maximum number of cycles. Default: 32
            initial_wpn: Starting Weighted Possibility Number. Default: 1.0
            wpn_bounds: (min, max) tuple for WPN bounds. Default: (-inf, inf)
            verbose: Print progress information. Default: False
            early_stopping: Enable intra-cycle early stopping when solution found. Default: True
            adaptive_sampling: Enable intelligent sampling for large N (N > sampling_threshold). Default: True
            sampling_threshold: Switch to sampling mode when N > this value. Default: 12
            sample_size: Maximum number of combinations to test per cycle when sampling. Default: 10000
            sampling_strategy: Strategy for sampling ('importance', 'random', 'progressive'). Default: 'importance'
            use_numba: Enable Numba JIT compilation for faster formula calculation. Default: True
            parallel: Enable parallel processing with multiprocessing. Default: True
            n_jobs: Number of parallel workers (-1 = all cores, 1 = no parallelism). Default: -1
            index_filtering: Enable dynamic index filtering (extremes→middle based on proximity). Default: False
            weight_mode: "A"/"accumulate" (multiplicative retention) or "B"/"replace" (overwrite/reset). Default: "A"
            late_initialization: Allow a zeroed Mode-A weight to activate after the first cycle. Default: False.
            late_initialization_base: Activation multiplier for previously zero Mode-A weights (default 1.0).
                An activated weight becomes late_initialization_base * WPN. Not used in first cycle.
            
        Raises:
            ValueError: If tolerance < 0 or max_iter < 1 or initial_wpn == 0
        """
        if tolerance < 0:
            raise ValueError(f"Tolerance must be non-negative, got {tolerance}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {max_iter}")
        if initial_wpn == 0:
            raise ValueError("initial_wpn cannot be zero")
        if wpn_bounds[0] >= wpn_bounds[1]:
            raise ValueError(f"Invalid WPN bounds: {wpn_bounds}")
        if sampling_threshold < 1:
            raise ValueError(f"sampling_threshold must be at least 1, got {sampling_threshold}")
        if sample_size < 1:
            raise ValueError(f"sample_size must be at least 1, got {sample_size}")
        if sampling_strategy not in ['importance', 'random', 'progressive']:
            raise ValueError(f"sampling_strategy must be 'importance', 'random', or 'progressive', got {sampling_strategy}")
        
        self.tolerance = tolerance
        self.max_iter = max_iter
        self.initial_wpn = initial_wpn
        self.wpn_bounds = wpn_bounds
        self.verbose = verbose
        self.early_stopping = early_stopping
        self.adaptive_sampling = adaptive_sampling
        self.sampling_threshold = sampling_threshold
        self.sample_size = sample_size
        self.sampling_strategy = sampling_strategy
        self.use_numba = use_numba and HAS_NUMBA  # Only enable if Numba available
        self.parallel = parallel
        self.n_jobs = n_jobs if n_jobs != -1 else mp.cpu_count()
        self.index_filtering = index_filtering
        # Legacy 2026-02 constructor options. Modern callers can request the
        # truth table directly from find_optimal_weights; keep both APIs.
        if truth_table_format not in ('dataframe', 'csv', 'both'):
            raise ValueError('truth_table_format must be dataframe, csv or both')
        self._legacy_return_truth_table = bool(return_truth_table)
        self._legacy_truth_table_format = truth_table_format
        self._legacy_truth_table_path = truth_table_path
        self.truth_table_ = None
        self.weight_mode = self._normalize_weight_mode(weight_mode)
        if not isinstance(late_initialization, bool):
            raise ValueError("late_initialization must be a boolean")
        if not np.isfinite(late_initialization_base) or late_initialization_base <= 0:
            raise ValueError("late_initialization_base must be finite and positive")
        self.late_initialization = late_initialization
        self.late_initialization_base = float(late_initialization_base)
        if not isinstance(allow_negative_wpn, bool):
            raise ValueError("allow_negative_wpn must be boolean")
        if wpn_strategy not in ("progressive", "adaptive", "geometric", "legacy"):
            raise ValueError("wpn_strategy must be progressive, adaptive, geometric, or legacy")
        self.allow_negative_wpn = allow_negative_wpn
        self.wpn_strategy = wpn_strategy
        self._wpn_controller = WPNController(
            allow_negative_wpn=allow_negative_wpn, q_bounds=wpn_bounds,
            min_abs=min_factor_abs, max_abs=max_factor_abs,
            bisection_steps=bisection_steps, geometric_steps=geometric_steps)
        if self.weight_mode == 'A' and self.wpn_strategy != 'legacy':
            if not self._wpn_controller.allowed(float(initial_wpn)):
                raise ValueError('initial_wpn is outside permitted WPN domain')

        # History tracking
        self.history = {
            'cycles': [],
            'wpn_evolution': [],
            'best_delta_evolution': [],
            'early_stops': [],  # Track when early stopping occurred
            'filtering_history': []  # Track filtered indices per cycle
        }
    
    @staticmethod
    def _normalize_weight_mode(mode: str) -> str:
        if not isinstance(mode, str):
            raise ValueError("weight_mode must be 'A'/'accumulate' or 'B'/'replace'")
        mapping = {"a": "A", "accumulate": "A", "b": "B", "replace": "B"}
        try:
            return mapping[mode.strip().lower()]
        except KeyError:
            raise ValueError("weight_mode must be 'A'/'accumulate' or 'B'/'replace'") from None

    def set_weight_mode(self, mode: str) -> None:
        """Select a different experimental policy for subsequent searches."""
        self.weight_mode = self._normalize_weight_mode(mode)

    def _candidate_weights(self, weights: np.ndarray, combo: np.ndarray,
                           wpn: float, index_filtered: Optional[List[int]],
                           initializing: bool = False) -> np.ndarray:
        """Apply A/B only to active positions; inactive positions remain frozen."""
        updated = np.array(weights, dtype=float, copy=True)
        active = range(len(weights)) if index_filtered is None else index_filtered
        for idx in active:
            if self.weight_mode == "A":
                if combo[idx]:
                    if initializing:
                        updated[idx] = wpn
                    elif weights[idx] != 0.0:
                        updated[idx] = weights[idx] * wpn
                    elif self.late_initialization:
                        updated[idx] = self.late_initialization_base * wpn
            else:
                updated[idx] = wpn if combo[idx] else 0.0
        return updated

    def find_optimal_weights(self,
                            coefficients: Union[List[float], np.ndarray],
                            target: float,
                            tolerance: Optional[float] = None,
                            max_iter: Optional[int] = None,
                            return_truth_table: bool = False,
                            save_csv: bool = False,
                            csv_filename: str = 'truth_table.csv',
                            weight_mode: Optional[str] = None,
                            wpn_strategy: Optional[str] = None) -> Union[np.ndarray, Tuple]:
        """Optimize weights; preserve old constructor-based truth-table API.

        Explicit method return_truth_table=True returns (weights, table).
        The legacy constructor switch instead saves the table to
        ``truth_table_`` and returns only weights.
        """
        legacy = self._legacy_return_truth_table and not return_truth_table
        want_table = return_truth_table or legacy
        want_csv = save_csv or (legacy and self._legacy_truth_table_format in ('csv', 'both'))
        filename = (self._legacy_truth_table_path if legacy and not save_csv
                    else csv_filename)
        out = self._find_optimal_weights_impl(
            coefficients, target, tolerance, max_iter, want_table,
            want_csv, filename, weight_mode, wpn_strategy)
        if want_table:
            self.truth_table_ = out[1]
        if legacy:
            return out[0]
        return out

    def _find_optimal_weights_impl(self,
                            coefficients: Union[List[float], np.ndarray],
                            target: float,
                            tolerance: Optional[float] = None,
                            max_iter: Optional[int] = None,
                            return_truth_table: bool = False,
                            save_csv: bool = False,
                            csv_filename: str = 'truth_table.csv',
                            weight_mode: Optional[str] = None,
                            wpn_strategy: Optional[str] = None) -> Union[np.ndarray, Tuple]:
        """
        Find optimal weights W such that coefficients · W ≈ target.
        
        Args:
            coefficients: Array [A, B, C, ...] of N parameters
            target: Desired result value
            tolerance: Override constructor tolerance for this search. Default: use self.tolerance
            max_iter: Override constructor max_iter for this search. Default: use self.max_iter
            return_truth_table: Return full truth table. Default: False
            save_csv: Save truth table to CSV file. Default: False
            csv_filename: CSV filename if save_csv=True. Default: 'truth_table.csv'
            weight_mode: Optional override 'A' or 'B' for this and subsequent calls.
            
        Returns:
            weights: Array [W1, W2, ..., WN] of optimal weights
            truth_table (optional): DataFrame or list of dicts with all tested combinations
            
        Raises:
            ValueError: If coefficients is empty or contains only zeros
            
        Example:
            >>> # Use constructor defaults
            >>> search = WeightCombinationSearch(tolerance=2, max_iter=50)
            >>> weights = search.find_optimal_weights([15, 47, -12], target=28)
            >>> 
            >>> # Override for specific search
            >>> weights = search.find_optimal_weights([10, 20, 30], target=60, 
            ...                                        tolerance=1, max_iter=100)
        """
        if weight_mode is not None:
            self.set_weight_mode(weight_mode)
        if wpn_strategy is not None:
            if wpn_strategy not in ('progressive', 'adaptive', 'geometric', 'legacy'):
                raise ValueError('Unknown wpn_strategy')
            self.wpn_strategy = wpn_strategy
        # Use method parameters if provided, otherwise use instance defaults
        tolerance = tolerance if tolerance is not None else self.tolerance
        max_iter = max_iter if max_iter is not None else self.max_iter
        
        # Validate overridden parameters
        if tolerance < 0:
            raise ValueError(f"tolerance must be non-negative, got {tolerance}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {max_iter}")
        # Fresh history for each independent experiment.
        self.history = {"cycles": [], "wpn_evolution": [],
                        "best_delta_evolution": [], "early_stops": [],
                        "filtering_history": [], "best_result": None,
                        "best_error": None, "converged": False,
                        "weight_mode": self.weight_mode,
                        "late_initialization": self.late_initialization}
        if not np.isfinite(float(target)):
            raise ValueError("target must be finite")
        if not np.isfinite(self.initial_wpn):
            raise ValueError("initial_wpn must be finite")
        # Input validation
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.ndim != 1:
            raise ValueError("coefficients must be a 1D vector")
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("coefficients must all be finite")
        if len(coefficients) == 0:
            raise ValueError("coefficients cannot be empty")
        if not np.any(coefficients != 0.0):
            if not (self.weight_mode == 'A' and self.wpn_strategy == 'progressive' and abs(target) <= tolerance):
                raise ValueError("all-zero coefficients cannot reach a nonzero target")
        
        n_params = len(coefficients)
        
        # Index filtering setup (if enabled)
        if self.index_filtering:
            # Sort coefficients (smallest to largest)
            coeffs_sorted = np.sort(coefficients)
            sort_indices = np.argsort(coefficients)  # Mapping: sorted_idx -> original_idx
            inverse_sort_indices = np.argsort(sort_indices)  # Mapping: original_idx -> sorted_idx
            
            # Use sorted coefficients for optimization
            coefficients_working = coeffs_sorted
        else:
            # Use original order
            coefficients_working = coefficients
            sort_indices = None
            inverse_sort_indices = None
        
        if self.verbose:
            logger.info(f"Starting WeightCombinationSearch:")
            logger.info(f"  Parameters: {n_params}")
            logger.info(f"  Target: {target}")
            logger.info(f"  Tolerance: {tolerance}")
            logger.info(f"  Max iterations: {max_iter}")
            logger.info(f"  Index filtering: {'enabled' if self.index_filtering else 'disabled'}")
            if self.index_filtering:
                logger.info(f"  Sorted coefficients: {coefficients_working}")
        
        # WCS-A adaptive engine: first cycle builds a binary truth table;
        # subsequent cycles propose one WPN, then evaluate a single table.
        # Legacy mode and B remain accessible for compatibility/research.
        if self.weight_mode == 'A' and self.wpn_strategy == 'progressive':
            return self._find_progressive(
                coefficients_working, target, float(tolerance), int(max_iter),
                return_truth_table, save_csv, csv_filename,
                inverse_sort_indices)
        if self.weight_mode == 'A' and self.wpn_strategy != 'legacy':
            return self._find_adaptive(
                coefficients_working, target, float(tolerance), int(max_iter),
                return_truth_table, save_csv, csv_filename,
                inverse_sort_indices)

        # Initialize
        W = np.zeros(n_params)
        WPN = self.initial_wpn
        truth_table = []
        previous_winner_result = 0.0  # Track previous cycle's winner result for filtering
        previous_index_filtered = None  # Track previous cycle's filtered indices
        best_global_weights = W.copy()
        best_global_error = abs(float(target))
        best_global_result = 0.0
        def output_weights(w):
            return w.copy() if inverse_sort_indices is None else w[inverse_sort_indices].copy()
        
        # Main search loop
        for cycle in range(max_iter):
            if self.verbose:
                logger.info(f"\nCycle {cycle + 1}/{max_iter} (WPN={WPN:.4f}, W={W})")
            
            # Calculate current result for filtering decision
            if self.index_filtering:
                # Use previous winner's result for filtering decision
                # This avoids lag: filtering uses the actual result after weight updates
                current_result = previous_winner_result
                
                # Calculate which indices to optimize this cycle
                index_filtered = _calculate_index_filtered(target, current_result, n_params)
                
                # Filter to valid indices only (0 to n_params-1)
                index_filtered = list(dict.fromkeys(idx for idx in index_filtered if 0 <= idx < n_params))
                if not index_filtered:
                    # Explicit fallback, never silently equate an empty filter to None.
                    index_filtered = list(range(n_params))
                
                # Store in history
                self.history['filtering_history'].append({
                    'cycle': cycle + 1,
                    'result': current_result,
                    'percentage': 1 - abs(target - current_result)/abs(target) if target != 0 else 0,
                    'index_filtered': index_filtered.copy(),
                    'num_filtered': len(index_filtered)
                })
                
                if self.verbose:
                    percentage = 1 - abs(target - current_result)/abs(target) if target != 0 else 0
                    logger.info(f"  📊 Current result: {current_result:.4f} ({percentage*100:.2f}% accurate)")
                    logger.info(f"  🔍 Index filtering: {len(index_filtered)} out of {n_params} indices")
                    if len(index_filtered) <= 10:
                        logger.info(f"      Filtered indices: {index_filtered}")
                
                # Determine n_params for combination generation
                n_params_filtered = len(index_filtered) if len(index_filtered) > 0 else n_params
            else:
                # No filtering, use all parameters
                index_filtered = None
                n_params_filtered = n_params
            
            # Generate combinations (exhaustive or sampled)
            # If filtering enabled, generate for filtered space
            if self.adaptive_sampling and n_params_filtered > self.sampling_threshold:
                # ADAPTIVE SAMPLING MODE for large N
                combos = self._generate_sampled_combinations(n_params, coefficients_working, self.sample_size, self.sampling_strategy, index_filtered)
                if self.verbose:
                    logger.info(f"  🎯 Adaptive sampling: testing {len(combos):,} of {2**n_params_filtered-1:,} combinations")
            else:
                # EXHAUSTIVE MODE for small N
                combos = self._generate_combinations(n_params, index_filtered)
            
            # Track best winner during iteration (Selection Sort pattern)
            best_winner = None
            best_delta = float('inf')
            early_stopped = False
            early_stop_line = None
            
            # For truth table and WPN adjustment, we still need all results
            # But we track the winner incrementally
            cycle_results = []
            
            for line_num, combo in enumerate(combos):
                # Calculate result using core formula
                result = self._calculate_result(coefficients_working, W, combo, WPN, index_filtered,
                                                initializing=(cycle == 0))
                
                if not np.isfinite(result):
                    continue  # Never let inf/nan win or contaminate the search.
                # Calculate differences
                delta_abs = abs(result - target)
                delta_cond = result - target
                
                combo_data = {
                    'combo': combo,
                    'result': result,
                    'delta_abs': delta_abs,
                    'delta_cond': delta_cond,
                    'line_num': line_num
                }
                
                # Store for WPN adjustment and truth table
                cycle_results.append(combo_data)
                
                # Record in truth table
                truth_table.append({
                    'cycle': cycle + 1,
                    'line': line_num + 1,
                    'combo': tuple(combo),  # Working (sorted) order when filtering
                    'combo_original': tuple(combo if inverse_sort_indices is None else combo[inverse_sort_indices]),
                    'weights_before': W.copy(),
                    'wpn': WPN,
                    'result': result,
                    'delta_abs': delta_abs,
                    'delta_cond': delta_cond,
                    'is_winner': False,
                    'weight_mode': self.weight_mode,
                    'initializing': cycle == 0,
                    'late_initialization': self.late_initialization
                })
                
                # SELECTION SORT PATTERN: Track best winner during iteration
                if delta_abs < best_delta or (delta_abs == best_delta and (best_winner is None or result > best_winner['result'])):
                    # New best found (or tie-break: prefer result > target)
                    best_delta = delta_abs
                    best_winner = combo_data
                
                if self.verbose and line_num < 5:  # Show first few lines
                    logger.info(f"  Line {line_num+1}: combo={combo}, result={result:.4f}, Δ={delta_abs:.4f}")
                    if delta_abs == best_delta:
                        logger.info(f"    ✓ New best!")
                
                # Retain the best *committed* candidate across cycles, even if
                # subsequent WPN adjustments worsen the approximation.
                if delta_abs < best_global_error:
                    best_global_error = float(delta_abs)
                    best_global_result = float(result)
                    best_global_weights = self._candidate_weights(W, combo, WPN, index_filtered,
                                                                   initializing=(cycle == 0))
                # INTRA-CYCLE EARLY STOPPING
                if self.early_stopping and delta_abs <= tolerance:
                    early_stopped = True
                    early_stop_line = line_num + 1
                    
                    # Ensure this is the winner (it has delta <= tolerance)
                    best_winner = combo_data
                    best_delta = delta_abs
                    
                    if self.verbose:
                        logger.info(f"  ⚡ EARLY STOP at line {line_num+1}/{len(combos)}: Δ={delta_abs:.4f} ≤ {tolerance}")
                        logger.info(f"  Skipped {len(combos) - line_num - 1:,} remaining combinations")
                    
                    break  # Exit combo loop immediately
            
            # Winner is already tracked! No need to search again.
            winner = best_winner
            if winner is None:
                break  # All candidates non-finite; retain best previous candidate.

            
            # Mark winner in truth table
            if winner:
                winner_line_num = winner['line_num']
                winner_index = len(truth_table) - len(cycle_results) + winner_line_num
                truth_table[winner_index]['is_winner'] = True
                
                if self.verbose and not early_stopped:
                    logger.info(f"  Winner: Line {winner_line_num+1}, Δ={winner['delta_abs']:.4f}")
                
                # Track early stop in history
                if early_stopped:
                    self.history['early_stops'].append({
                        'cycle': cycle + 1,
                        'line': early_stop_line,
                        'total_combos': len(combos),
                        'tested_combos': early_stop_line,
                        'skipped_combos': len(combos) - early_stop_line
                    })
            
            # Track history BEFORE any return (bug fix: was after convergence check)
            self.history['cycles'].append(cycle + 1)
            self.history['wpn_evolution'].append(WPN)
            self.history['best_delta_evolution'].append(winner['delta_abs'])
            
            # Commit exactly the same candidate used to evaluate each truth-table row.
            W = self._candidate_weights(W, winner['combo'], WPN, index_filtered,
                                        initializing=(cycle == 0))
            committed_result = float(np.dot(coefficients_working, W))
            if not np.isclose(committed_result, winner['result'], atol=1e-9, rtol=1e-12):
                raise ArithmeticError("Candidate evaluation and committed weights disagree")
            if winner['delta_abs'] <= tolerance:
                self.history['converged'] = True
                self.history['best_error'] = float(winner['delta_abs'])
                self.history['best_result'] = committed_result
                if save_csv:
                    self._save_truth_table_csv(truth_table, csv_filename)
                result_weights = output_weights(W)
                if return_truth_table:
                    return result_weights, self._format_truth_table(truth_table)
                return result_weights

            if self.verbose:
                logger.info(f"  Updated weights: W={W}")
            
            # Update previous_winner_result for next cycle's filtering
            if self.index_filtering:
                previous_winner_result = committed_result
            
            # Adjust WPN for next cycle based on NEW RULES
            old_wpn = WPN
            
            if self.index_filtering:
                # NEW WPN ADJUSTMENT LOGIC
                current_index_filtered_set = set(index_filtered) if index_filtered else set()
                prev_index_filtered_set = set(previous_index_filtered) if previous_index_filtered else set()
                
                filter_changed = current_index_filtered_set != prev_index_filtered_set
                
                if filter_changed:
                    # Rule 1: Index filter changed → Reset WPN to base value
                    if self.verbose:
                        logger.info(f"  🔄 Filter changed! Resetting WPN...")
                    
                    # Check if we need negative WPN
                    # Condition: result > target AND all filtered coeffs with W[i]==0 are positive
                    if winner['result'] > target:
                        # Check if all available (non-fixed) filtered coefficients are positive
                        all_positive = True
                        if index_filtered:
                            for idx in index_filtered:
                                if W[idx] == 0 and coefficients_working[idx] <= 0:
                                    all_positive = False
                                    break
                        
                        if all_positive:
                            WPN = -1.0  # Use negative WPN
                            if self.verbose:
                                logger.info(f"  ⚠️  Result > target AND all filtered coeffs positive → WPN = -1")
                        else:
                            WPN = 1.0
                    else:
                        WPN = 1.0  # Result < target, use positive
                else:
                    # Rule 2: Filter stayed same → Adjust magnitude
                    if winner['result'] < target:
                        # Result too low, double WPN to accelerate growth
                        WPN = WPN * 2
                        if self.verbose:
                            logger.info(f"  📈 Same filter, result < target → Double WPN")
                    else:
                        # Result too high, halve WPN to fine-tune
                        WPN = WPN / 2
                        if self.verbose:
                            logger.info(f"  📉 Same filter, result > target → Halve WPN")
                
                # Update previous_index_filtered for next cycle
                previous_index_filtered = index_filtered.copy() if index_filtered else None
                
                # Apply bounds
                WPN = np.clip(WPN, self.wpn_bounds[0], self.wpn_bounds[1])
            else:
                # Original logic for non-filtering mode
                WPN = self._adjust_wpn(cycle_results, WPN)
            
            if not np.isfinite(WPN) or WPN == 0.0:
                if self.verbose:
                    logger.warning("Stopping: WPN reached zero or non-finite value")
                break
            if self.verbose:
                logger.info(f"  WPN: {old_wpn:.4f} → {WPN:.4f}")
        
        # Exhaustion or numerical stop: return the best actual candidate observed.
        self.history['best_error'] = best_global_error
        self.history['best_result'] = best_global_result
        if self.verbose:
            logger.warning("Search stopped without meeting tolerance; best Δ=%s", best_global_error)
        if save_csv:
            self._save_truth_table_csv(truth_table, csv_filename)
        result_weights = output_weights(best_global_weights)
        if return_truth_table:
            return result_weights, self._format_truth_table(truth_table)
        return result_weights


    def _find_progressive(self, coefficients: np.ndarray, target: float,
                          tolerance: float, max_iter: int, return_truth_table: bool,
                          save_csv: bool, csv_filename: str,
                          inverse_sort_indices: Optional[np.ndarray]):
        """WCS-A with observable geometric WPN trials before bisection.

        The FIRST row of the FIRST truth table is always the all-zero mask
        evaluated on W=0 with WPN=1. It is an immediately valid solution for
        target=0. For a nonzero target, initialization must select a nonempty
        mask even if the zero row has lower residual: otherwise every weight
        would remain permanently zero under conventional multiplication.

        In each later cycle the committed weights are *frozen* while WPN
        trials inspect complete truth tables: 2,4,... or .5,.25,... (and
        optional negative factors). Upon finding a target crossing for a
        FIXED mask, we bisect that factor interval. Trials never mutate W.
        Exactly one winning mask and factor are committed per outer cycle.
        This distinction keeps the bisection mathematically meaningful.
        """
        n = len(coefficients)
        W = np.zeros(n, dtype=float)
        truth_table = []
        self.history = dict(
            cycles=[], wpn_evolution=[], best_delta_evolution=[],
            early_stops=[], filtering_history=[], cycle_details=[],
            controller_probes=[], wpn_trials=[], best_result=0.0,
            best_error=abs(float(target)), converged=False,
            weight_mode='A', allow_negative_wpn=self.allow_negative_wpn,
            late_initialization=self.late_initialization,
            wpn_strategy='progressive', stop_reason='max_iter')
        previous_filter = None
        probe_serial = 0
        eps = max(1e-14, tolerance * 1e-5)

        def filter_indices(cycle, result):
            nonlocal previous_filter
            if self.index_filtering:
                raw = _calculate_index_filtered(target, result, n)
                indices = list(dict.fromkeys(int(i) for i in raw if 0 <= int(i) < n))
                if not indices:
                    indices = list(range(n))
            else:
                indices = list(range(n))
            fallback = False
            if cycle > 0 and not self.late_initialization:
                active = [i for i in indices if W[i] != 0.0]
                if not active:
                    active = [i for i in range(n) if W[i] != 0.0]
                    fallback = bool(active)
                indices = active
            self.history['filtering_history'].append(dict(
                cycle=cycle+1, result=float(result), index_filtered=indices[:],
                num_filtered=len(indices), fallback_to_active=fallback,
                changed=(previous_filter is not None and indices != previous_filter)))
            previous_filter = indices[:]
            return indices

        def possible_masks(indices):
            zero = np.zeros(n, dtype=bool)
            if not indices:
                return [zero]
            if self.adaptive_sampling and len(indices) > self.sampling_threshold:
                rest = self._generate_sampled_combinations(
                    n, coefficients, self.sample_size, self.sampling_strategy, indices)
            else:
                rest = self._generate_combinations(n, indices)
            # Always put the zero mask first, even if sampling is used.
            return [zero] + [m for m in rest if np.any(m)]

        def test_table(cycle, q, stage, indices, masks, initializing=False):
            nonlocal probe_serial
            assert self._wpn_controller.allowed(float(q))
            probe_serial += 1
            local_rows = []
            best = None
            for j, mask in enumerate(masks):
                candidate = self._candidate_weights(
                    W, mask, q, indices, initializing=initializing)
                if not np.isfinite(candidate).all():
                    continue
                value = float(np.dot(coefficients, candidate))
                if not np.isfinite(value):
                    continue
                error = abs(value-target)
                mask_str = ''.join(str(int(x)) for x in mask)
                combo_orig = (tuple(bool(x) for x in mask) if inverse_sort_indices is None
                              else tuple(bool(x) for x in mask[inverse_sort_indices]))
                row = dict(cycle=cycle+1, probe=probe_serial, stage=stage,
                           line=j, combo=tuple(bool(x) for x in mask),
                           combo_original=combo_orig,
                           mask=mask_str, weights_before=W.copy(),
                           weights_after=candidate.copy(), wpn=float(q),
                           result=value, delta_abs=float(error),
                           delta_cond=float(value-target), is_winner=False,
                           accepted=False, initializing=initializing,
                           weight_mode='A', late_initialization=self.late_initialization)
                truth_table.append(row)
                local_rows.append(row)
                # First q=1 table includes zero, but a nonzero target must
                # activate at least one coefficient to permit refinement.
                can_choose = not(initializing and abs(target) > tolerance and
                                 (not np.any(mask) or
                                  not np.any(np.logical_and(mask, coefficients != 0))))
                if can_choose:
                    score = (error, int(np.sum(mask)), mask_str)
                    if best is None or score < best[0]:
                        best = (score, row)
            self.history['wpn_trials'].append(dict(
                cycle=cycle+1, probe=probe_serial, stage=stage, wpn=float(q),
                rows_evaluated=len(local_rows), best_error=(None if best is None else best[0][0]),
                best_mask=(None if best is None else best[1]['mask'])))
            return (None if best is None else best[1]), local_rows

        def commit(cycle, row, indices):
            nonlocal W
            row['is_winner'] = True
            row['accepted'] = True
            old = W.copy()
            W = row['weights_after'].copy()
            computed = float(np.dot(coefficients, W))
            if not np.isclose(computed, row['result'], rtol=1e-12, atol=1e-10):
                raise ArithmeticError('Candidate evaluation and commit disagree')
            err = abs(computed-target)
            self.history['cycles'].append(cycle+1)
            self.history['wpn_evolution'].append(row['wpn'])
            self.history['best_delta_evolution'].append(err)
            self.history['cycle_details'].append(dict(
                cycle=cycle+1, wpn=row['wpn'], weights_before=old.tolist(),
                weights_after=W.tolist(), mask=row['mask'], result=computed,
                error=err, indices=indices[:],
                probes_used=len([p for p in self.history['wpn_trials'] if p['cycle']==cycle+1])))
            self.history['best_result'] = computed
            self.history['best_error'] = err
            if err <= tolerance:
                self.history['converged'] = True
                self.history['stop_reason'] = 'tolerance'
            return computed

        def finalize():
            w_final = W.copy() if inverse_sort_indices is None else W[inverse_sort_indices].copy()
            if save_csv:
                self._save_truth_table_csv(truth_table,csv_filename)
            if return_truth_table:
                return w_final, self._format_truth_table(truth_table)
            return w_final

        # Mandatory FIRST truth table: q=1, W=0, 00...0 is row zero.
        indices = filter_indices(0, 0.0)
        masks = possible_masks(indices)
        if not self._wpn_controller.allowed(float(self.initial_wpn)):
            self.history['stop_reason']='initial_factor_out_of_bounds'
            return finalize()
        initial_best, initial_rows = test_table(
            0, float(self.initial_wpn), 'initialization', indices, masks, initializing=True)
        zero_row = initial_rows[0] if initial_rows else None
        if zero_row is not None and abs(target) <= tolerance:
            commit(0, zero_row, indices)
            return finalize()
        if initial_best is None:
            self.history['stop_reason']='no_initial_mask'
            return finalize()
        commit(0, initial_best, indices)
        if self.history['converged'] or max_iter == 1:
            return finalize()

        ctl=self._wpn_controller
        # Powers belong to accepted WPN iterations, not merely to hidden
        # factor proposals. A successful q=2 is COMMITTED before trying q=4.
        power_indices = {'growth':1, 'decay':1, 'negative_growth':1, 'negative_decay':1}
        for cycle in range(1,max_iter):
            r0=float(np.dot(coefficients,W))
            if abs(r0-target) <= tolerance:
                self.history['converged']=True
                self.history['stop_reason']='tolerance'
                break
            indices = filter_indices(cycle, r0)
            masks = possible_masks(indices)
            if len(masks)==1:
                self.history['stop_reason']='no_active_weights'
                break
            # Sign analysis is used ONLY to choose the exploration direction,
            # NEVER to jump to the analytically optimal factor.
            slopes = []
            for mask in masks[1:]:
                c = 0.0
                shift = 0.0
                for i,bit in enumerate(mask):
                    if bit:
                        if W[i] != 0:
                            c += coefficients[i] * W[i]
                        elif self.late_initialization:
                            c += coefficients[i] * self.late_initialization_base
                            shift += coefficients[i] * self.late_initialization_base
                if c:
                    # For late activation: R(q) = R0 + shift + (q-1)*slope.
                    # Ordinary WCS-A always has shift = 0.
                    slopes.append((mask,float(c),float(shift)))
            if not slopes:
                self.history['stop_reason']='no_effective_masks'
                break
            delta=target-r0
            directions=[]
            # A positive-factor root may lie in (1,inf) or (0,1).
            roots = []
            for _,c,shift in slopes:
                root = 1.0 + (target-r0-shift)/c
                if np.isfinite(root) and ctl.allowed(float(root)):
                    roots.append(float(root))
            if any(q>1 for q in roots): directions.append('growth')
            if any(0<q<1 for q in roots): directions.append('decay')
            if any(q<=-1 for q in roots): directions.append('negative_growth')
            if any(-1<q<0 for q in roots): directions.append('negative_decay')
            # When exact root lies outside allowed domain, still probe toward
            # the closest feasible boundary (useful for bounded WPN cycles).
            if not directions:
                if any((target-r0-shift)*c>0 for _,c,shift in slopes): directions.append('growth')
                if any((target-r0-shift)*c<0 for _,c,shift in slopes): directions.append('decay')
                if self.allow_negative_wpn and not any(x.startswith('negative') for x in directions):
                    directions.append('negative_growth')
            if not directions:
                self.history['stop_reason']='no_factor_direction'
                break

            best = None
            bracket = None
            probes_for_cycle=0
            committed_geometric = False
            # Each trial means one complete truth table on the SAME W.
            for direction in directions:
                prev_q = -1.0 if direction.startswith('negative') else 1.0
                for k in range(power_indices[direction],ctl.geometric_steps+1):
                    if direction=='growth': q=2.0**k
                    elif direction=='decay': q=2.0**-k
                    elif direction=='negative_growth': q=-(2.0**(k-1))
                    else: q=-(2.0**-(k-1))
                    if not ctl.allowed(q):
                        # Once bounds exclude this branch, further powers of
                        # two cannot re-enter the allowed interval.
                        break
                    table_best, rows = test_table(cycle,q,'geometric_'+direction,indices,masks)
                    probes_for_cycle+=1
                    if table_best is not None:
                        score=(table_best['delta_abs'],int(sum(table_best['combo'])),probes_for_cycle)
                        if best is None or score<best[0]: best=(score,table_best)
                        if table_best['delta_abs'] < abs(r0-target) - eps:
                            # This is an actual accepted WCS iteration,
                            # not an uncommitted exploratory approximation.
                            committed_geometric = True
                            next_k = k+1
                            if direction=='growth': next_q=2.0**next_k
                            elif direction=='decay': next_q=2.0**-next_k
                            elif direction=='negative_growth': next_q=-(2.0**(next_k-1))
                            else: next_q=-(2.0**-(next_k-1))
                            # Per-cycle WPN bounds must not permanently stall
                            # cumulative multiplication: repeat the largest
                            # allowed geometric factor when the next exceeds
                            # the configured bounds.
                            power_indices[direction] = next_k if ctl.allowed(next_q) else k
                            break
                    # Find a SIGN CHANGE for one fixed mask. Do not bisect
                    # the envelope min_b |R_b(q)-target| (non-monotone).
                    for mask,c,shift in slopes:
                        base_val=r0+shift+(prev_q-1.0)*c
                        trial_val=r0+shift+(q-1.0)*c
                        if (base_val-target)*(trial_val-target)<=0:
                            bracket=(float(prev_q),float(q),mask.copy(),float(c),float(shift))
                            break
                    if bracket is not None: break
                    prev_q=q
                if committed_geometric or bracket is not None: break

            if bracket is not None and not committed_geometric:
                lo,hi,ref_mask,c,shift=bracket
                if lo>hi: lo,hi=hi,lo
                flo=r0+shift+(lo-1)*c-target
                # Bisect ONLY the crossing function of the fixed mask.
                for j in range(ctl.bisection_steps):
                    mid=(lo+hi)*0.5
                    if mid in (lo,hi) or not ctl.allowed(mid):
                        break
                    table_best, rows = test_table(cycle,mid,'bisection',indices,masks)
                    probes_for_cycle+=1
                    if table_best is not None:
                        score=(table_best['delta_abs'],int(sum(table_best['combo'])),probes_for_cycle)
                        if best is None or score<best[0]: best=(score,table_best)
                    fm=r0+shift+(mid-1)*c-target
                    if fm==0 or (best is not None and best[0][0]<=tolerance):
                        break
                    if (flo<=0<=fm) or (flo>=0>=fm): hi=mid
                    else: lo,flo=mid,fm
            self.history['controller_probes'].append(dict(
                cycle=cycle+1, directions=directions, geometric_bracket_found=bracket is not None,
                committed_geometric=committed_geometric,
                proposals_tested=probes_for_cycle, strategy='progressive'))
            if best is None or best[0][0]>=abs(r0-target)-eps:
                self.history['stop_reason']='no_improvement'
                break
            commit(cycle,best[1],indices)
            if self.history['converged']:
                break
        return finalize()

    def _find_adaptive(self, coefficients: np.ndarray, target: float,
                       tolerance: float, max_iter: int, return_truth_table: bool,
                       save_csv: bool, csv_filename: str,
                       inverse_sort_indices: Optional[np.ndarray]):
        """Sign-aware WPN controller for cumulative Mode A.

        Each accepted iteration has a single WPN shared across its truth table.
        The factor proposal stage keeps weights frozen; it uses geometric
        bracketing and bisection for *fixed masks*, then evaluates a complete
        single-factor truth table before committing. No claim of TSP optimality.
        """
        W = np.zeros(len(coefficients), dtype=float)
        truth_table = []
        best_w = None
        best_error = float('inf')
        best_result = None
        previous_filter = None
        self.history = dict(cycles=[], wpn_evolution=[], best_delta_evolution=[],
                            early_stops=[], filtering_history=[], cycle_details=[],
                            controller_probes=[], best_result=None, best_error=None,
                            converged=False, weight_mode='A',
                            allow_negative_wpn=self.allow_negative_wpn,
                            late_initialization=self.late_initialization,
                            wpn_strategy=self.wpn_strategy, stop_reason='max_iter')

        def indices_for_cycle(cycle, current_result):
            nonlocal previous_filter
            if self.index_filtering:
                requested = list(dict.fromkeys(
                    int(i) for i in _calculate_index_filtered(target, current_result, len(W))
                    if 0 <= i < len(W)))
            else:
                requested = list(range(len(W)))
            if not requested:
                requested = list(range(len(W)))
            fallback = False
            if cycle > 0 and not self.late_initialization:
                requested_active = [i for i in requested if W[i] != 0]
                if not requested_active:
                    # Changing the filter never revives zero weights. Fall back
                    # to weights already active, and record this explicitly.
                    requested_active = [i for i, weight in enumerate(W) if weight != 0]
                    fallback = bool(requested_active)
                requested = requested_active
            self.history['filtering_history'].append(dict(
                cycle=cycle+1, result=float(current_result),
                index_filtered=requested.copy(), num_filtered=len(requested),
                fallback_to_active=fallback,
                changed=(previous_filter is not None and requested != previous_filter)))
            previous_filter = requested.copy()
            return requested

        def eligible_combos(indices):
            if not indices:
                return []
            if self.adaptive_sampling and len(indices) > self.sampling_threshold:
                return self._generate_sampled_combinations(
                    len(W),coefficients,self.sample_size,self.sampling_strategy,indices)
            return self._generate_combinations(len(W),indices)

        for cycle in range(max_iter):
            current_result = float(np.dot(coefficients, W))
            filt = indices_for_cycle(cycle, current_result)
            if not filt:
                self.history['stop_reason'] = 'no_active_weights'
                break
            combos = eligible_combos(filt)
            if not combos:
                self.history['stop_reason'] = 'no_combinations'
                break

            controller = dict(proposals_tested=0, bisection_probes=0,
                              baseline_result=current_result, strategy='initialization')
            proposal = None
            if cycle == 0:
                q = float(self.initial_wpn)
            else:
                proposal, controller = self._wpn_controller.choose(
                    coefficients=coefficients,weights=W,target=float(target),
                    masks=combos,strategy=self.wpn_strategy,
                    late_initialization=self.late_initialization,
                    late_base=self.late_initialization_base)
                if proposal is None or not self._wpn_controller.allowed(proposal.q):
                    self.history['stop_reason'] = 'no_valid_factor'
                    break
                q = float(proposal.q)
            controller.update(cycle=cycle+1, wpn=q,
                              proposed_mask=None if proposal is None else
                              ''.join(str(int(b)) for b in proposal.mask),
                              factor_method='initialization' if proposal is None else proposal.method)
            self.history['controller_probes'].append(controller)

            winner = None
            winner_index = None
            rows_tested = 0
            for row_idx, combo in enumerate(combos):
                value = self._calculate_result(coefficients, W, combo, q, filt,
                                               initializing=(cycle == 0))
                if not np.isfinite(value):
                    continue
                error = abs(value-target)
                candidate = self._candidate_weights(W, combo, q, filt,
                                                    initializing=(cycle == 0))
                if not np.all(np.isfinite(candidate)):
                    continue
                if not np.isclose(np.dot(coefficients,candidate),value,
                                  rtol=1e-11,atol=1e-10):
                    raise ArithmeticError('WPN proposal/evaluation/commit mismatch')
                combo_orig = (tuple(combo) if inverse_sort_indices is None
                              else tuple(combo[inverse_sort_indices]))
                row = dict(cycle=cycle+1,line=row_idx+1,combo=tuple(combo),
                           combo_original=combo_orig,weights_before=W.copy(),
                           weights_after=candidate.copy(),wpn=q,result=float(value),
                           delta_abs=float(error),delta_cond=float(value-target),
                           is_winner=False,weight_mode='A',
                           initializing=(cycle==0),
                           late_initialization=self.late_initialization)
                truth_table.append(row)
                rows_tested += 1
                if winner is None or (error,-value) < (winner['delta_abs'],-winner['result']):
                    winner = row
                    winner_index = len(truth_table)-1
                if self.early_stopping and error <= tolerance:
                    self.history['early_stops'].append(dict(
                        cycle=cycle+1, line=row_idx+1,
                        tested_combos=rows_tested,total_combos=len(combos)))
                    break
            if winner is None:
                self.history['stop_reason'] = 'no_finite_candidates'
                break

            old_error = abs(current_result-target)
            if cycle > 0 and winner['delta_abs'] >= old_error - 1e-14*max(1.0,abs(target)):
                # Keep the last committed state; all nonzero masks worsened or
                # failed to improve. In particular, zero weights remain locked.
                self.history['stop_reason'] = 'no_improvement'
                break
            truth_table[winner_index]['is_winner'] = True
            W = winner['weights_after'].copy()
            committed_result = float(np.dot(coefficients, W))
            committed_error = abs(committed_result-target)
            if best_w is None or committed_error < best_error:
                best_w, best_error, best_result = W.copy(), committed_error, committed_result
            self.history['cycles'].append(cycle+1)
            self.history['wpn_evolution'].append(q)
            self.history['best_delta_evolution'].append(committed_error)
            self.history['cycle_details'].append(dict(
                cycle=cycle+1,wpn=q,weights_before=winner['weights_before'].tolist(),
                weights_after=W.tolist(),mask=''.join(str(int(b)) for b in winner['combo']),
                result=committed_result,error=committed_error,indices=filt.copy(),
                evaluated=rows_tested))
            if committed_error <= tolerance:
                self.history['converged']=True
                self.history['stop_reason']='tolerance'
                break
        if best_w is None:
            # No feasible initialization candidate. This is a documented
            # search failure, not an asserted optimum.
            best_w = W.copy()
            best_result = float(np.dot(coefficients,W))
            best_error = abs(best_result-target)
        self.history['best_result'] = float(best_result)
        self.history['best_error'] = float(best_error)
        result_w = (best_w.copy() if inverse_sort_indices is None else
                    best_w[inverse_sort_indices].copy())
        if save_csv:
            self._save_truth_table_csv(truth_table,csv_filename)
        if return_truth_table:
            return result_w,self._format_truth_table(truth_table)
        return result_w

    def _generate_combinations(self, n_params: int, index_filtered: Optional[List[int]] = None) -> List[np.ndarray]:
        """
        Generate all 2^N - 1 combinations (exclude all-zeros).
        
        Args:
            n_params: Number of parameters (total if not filtering, filtered count if filtering)
            index_filtered: If provided, indices to optimize (filtering mode)
            
        Returns:
            List of boolean arrays representing combinations
            If filtering: arrays have full n_params length with only filtered indices varying
        """
        if index_filtered is not None:
            # FILTERING MODE: Generate combinations for filtered indices only
            n_filtered = len(index_filtered)
            if n_filtered == 0:
                # No indices to optimize, return empty
                return []
            
            # Generate all combinations for filtered indices
            filtered_combos = list(itertools.product([False, True], repeat=n_filtered))
            
            # Expand to full parameter space
            combos = []
            for filtered_combo in filtered_combos[1:]:  # Exclude all-zeros
                # Create full combo (all False initially)
                full_combo = np.zeros(n_params, dtype=bool)
                # Set filtered indices according to combo
                for i, idx in enumerate(index_filtered):
                    full_combo[idx] = filtered_combo[i]
                combos.append(full_combo)
            
            return combos
        else:
            # NORMAL MODE: Generate all 2^N combinations
            # Generate all 2^N combinations
            all_combos = list(itertools.product([False, True], repeat=n_params))
            
            # Exclude all-zeros (first combination)
            combos = [np.array(combo) for combo in all_combos[1:]]
            
            return combos
    
    def _generate_sampled_combinations(self, 
                                       n_params: int, 
                                       coefficients: np.ndarray,
                                       sample_size: int,
                                       strategy: str,
                                       index_filtered: Optional[List[int]] = None) -> List[np.ndarray]:
        """
        Generate sampled combinations for large N using intelligent sampling.
        
        With index filtering: samples from filtered combination space, removing extremes of range.
        
        Args:
            n_params: Number of parameters (filtered count if filtering)
            coefficients: Parameter values (for importance sampling)
            sample_size: Maximum number of combinations to generate
            strategy: Sampling strategy ('importance', 'random', 'progressive')
            index_filtered: If provided, indices to optimize (filtering mode)
            
        Returns:
            List of boolean arrays representing sampled combinations
        """
        if index_filtered is not None:
            n_filtered = len(index_filtered)
            if n_filtered == 0:
                return []
            
            total_combos = 2**n_filtered - 1  # Exclude all-zeros
        else:
            n_filtered = n_params
            total_combos = 2**n_params - 1
        
        actual_sample_size = min(sample_size, total_combos)
        
        # Remove extremes from sampling range (~20% from each end)
        if index_filtered is not None and total_combos > actual_sample_size:
            # Calculate extreme removal
            remove_fraction = 0.20  # Remove 20% from each end
            lower_bound = int(total_combos * remove_fraction)
            upper_bound = int(total_combos * (1 - remove_fraction))
            
            # Example: 16383 combos -> sample from 3277-13106 (middle 60%)
            sampling_range = (lower_bound, upper_bound)
        else:
            sampling_range = None
        
        if strategy == 'importance':
            return self._importance_sampling(n_params, coefficients, actual_sample_size, index_filtered, sampling_range)
        elif strategy == 'random':
            return self._random_sampling(n_params, actual_sample_size, index_filtered, sampling_range)
        elif strategy == 'progressive':
            return self._progressive_sampling(n_params, coefficients, actual_sample_size, index_filtered, sampling_range)
        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")
    
    def _importance_sampling(self, 
                            n_params: int, 
                            coefficients: np.ndarray, 
                            sample_size: int,
                            index_filtered: Optional[List[int]] = None,
                            sampling_range: Optional[Tuple[int, int]] = None) -> List[np.ndarray]:
        """
        Importance sampling: favor combinations with high-magnitude parameters.
        
        Strategy:
        - Parameters with larger absolute values are more likely to be selected
        - Ensures diverse coverage of combination space
        - Includes some pure single-parameter combinations
        - With filtering: only varies filtered indices
        
        Args:
            n_params: Number of parameters (total count)
            coefficients: Parameter values
            sample_size: Number of combinations to generate
            index_filtered: Optional list of indices to optimize (filtering mode)
            sampling_range: Optional (lower, upper) bounds for combo indices (removes extremes)
            
        Returns:
            List of sampled combinations
        """
        combos = []
        
        if index_filtered is not None:
            # FILTERING MODE
            n_filtered = len(index_filtered)
            if n_filtered == 0:
                return []
            
            # Calculate importance for filtered coefficients only
            filtered_coeffs = coefficients[index_filtered]
            importance = np.abs(filtered_coeffs)
            if importance.sum() > 0:
                importance = importance / importance.sum()
            else:
                importance = np.ones(n_filtered) / n_filtered
            
            # Always include single-parameter combinations for filtered indices
            for i in range(n_filtered):
                full_combo = np.zeros(n_params, dtype=bool)
                full_combo[index_filtered[i]] = True
                combos.append(full_combo)
            
            # Generate random combinations weighted by importance
            np.random.seed(42)
            remaining_samples = sample_size - n_filtered
            
            for _ in range(remaining_samples):
                filtered_combo = np.random.rand(n_filtered) < (importance * 2).clip(0, 0.8)
                
                if not filtered_combo.any():
                    filtered_combo[np.argmax(importance)] = True
                
                # Expand to full space
                full_combo = np.zeros(n_params, dtype=bool)
                for i, idx in enumerate(index_filtered):
                    full_combo[idx] = filtered_combo[i]
                
                combos.append(full_combo)
        else:
            # NORMAL MODE
            # Calculate importance weights (use absolute values)
            importance = np.abs(coefficients)
            if importance.sum() > 0:
                importance = importance / importance.sum()  # Normalize to probabilities
            else:
                importance = np.ones(n_params) / n_params  # Uniform if all zeros
            
            # Always include single-parameter combinations (pure selections)
            for i in range(n_params):
                combo = np.zeros(n_params, dtype=bool)
                combo[i] = True
                combos.append(combo)
            
            # Generate random combinations weighted by importance
            np.random.seed(42)  # For reproducibility
            remaining_samples = sample_size - n_params
            
            for _ in range(remaining_samples):
                # Each parameter selected independently with its importance probability
                # Modified: increase selection probability to get more "True" values
                combo = np.random.rand(n_params) < (importance * 2).clip(0, 0.8)
                
                # Ensure at least one True (exclude all-zeros)
                if not combo.any():
                    # Select the most important parameter
                    combo[np.argmax(importance)] = True
                
                combos.append(combo)
        
        return combos
    
    def _random_sampling(self, n_params: int, sample_size: int,
                        index_filtered: Optional[List[int]] = None,
                        sampling_range: Optional[Tuple[int, int]] = None) -> List[np.ndarray]:
        """
        Uniform random sampling of combination space.
        
        Args:
            n_params: Number of parameters
            sample_size: Number of combinations to generate
            index_filtered: Optional list of indices to optimize (filtering mode)
            sampling_range: Optional (lower, upper) bounds (not used in random, kept for interface)
            
        Returns:
            List of sampled combinations
        """
        combos = []
        np.random.seed(42)
        
        if index_filtered is not None:
            n_filtered = len(index_filtered)
            if n_filtered == 0:
                return []
            
            for _ in range(sample_size):
                filtered_combo = np.random.rand(n_filtered) < 0.5
                if not filtered_combo.any():
                    filtered_combo[np.random.randint(0, n_filtered)] = True
                
                full_combo = np.zeros(n_params, dtype=bool)
                for i, idx in enumerate(index_filtered):
                    full_combo[idx] = filtered_combo[i]
                combos.append(full_combo)
        else:
            for _ in range(sample_size):
                combo = np.random.rand(n_params) < 0.5
                if not combo.any():
                    combo[np.random.randint(0, n_params)] = True
                combos.append(combo)
        
        return combos
    
    def _progressive_sampling(self, 
                             n_params: int, 
                             coefficients: np.ndarray, 
                             sample_size: int,
                             index_filtered: Optional[List[int]] = None,
                             sampling_range: Optional[Tuple[int, int]] = None) -> List[np.ndarray]:
        """
        Progressive sampling: multi-stage refinement strategy.
        
        Stage 1: Random sample to explore space
        Stage 2: Importance-weighted sample around promising regions
        
        Args:
            n_params: Number of parameters
            coefficients: Parameter values
            sample_size: Number of combinations to generate
            index_filtered: Optional list of indices to optimize (filtering mode)
            sampling_range: Optional (lower, upper) bounds
            
        Returns:
            List of sampled combinations
        """
        combos = []
        
        # Stage 1: 40% random exploration
        stage1_size = int(sample_size * 0.4)
        combos.extend(self._random_sampling(n_params, stage1_size, index_filtered, sampling_range))
        
        # Stage 2: 60% importance-weighted exploitation
        stage2_size = sample_size - stage1_size
        combos.extend(self._importance_sampling(n_params, coefficients, stage2_size, index_filtered, sampling_range))
        
        return combos
    
    def _calculate_result(self,
                          coefficients: np.ndarray,
                          weights: np.ndarray,
                          combo: np.ndarray,
                          wpn: float,
                          index_filtered: Optional[List[int]] = None,
                          initializing: bool = False) -> float:
        """Evaluate the precise dot product produced by committing this combo.

        Mode A: first cycle seeds selected weights with WPN; later cycles
        multiply nonzero selected weights and preserve zero unless late
        initialization has been explicitly enabled.
        Mode B: selected -> WPN; unselected -> 0.
        Non-filtered weights are frozen in either mode.
        """
        if self.use_numba:
            mask = np.ones(len(coefficients), dtype=np.bool_) if index_filtered is None else np.zeros(len(coefficients), dtype=np.bool_)
            if index_filtered is not None:
                mask[index_filtered] = True
            return float(_calculate_result_numba(
                np.ascontiguousarray(coefficients, dtype=np.float64),
                np.ascontiguousarray(weights, dtype=np.float64),
                np.ascontiguousarray(combo, dtype=np.bool_),
                float(wpn), np.ascontiguousarray(mask), self.weight_mode == "A",
                initializing, self.late_initialization, self.late_initialization_base
            ))
        return float(np.dot(coefficients, self._candidate_weights(
            weights, combo, wpn, index_filtered, initializing=initializing)))

    def _find_winner(self, cycle_results: List[Dict]) -> Dict:
        """
        Find winner with tie breaking (result > target preferred).
        
        Args:
            cycle_results: List of result dicts from current cycle
            
        Returns:
            Winner dict with minimum absolute difference
        """
        # Find minimum absolute difference
        min_delta = min(r['delta_abs'] for r in cycle_results)
        
        # Get all winners with this delta
        winners = [r for r in cycle_results if r['delta_abs'] == min_delta]
        
        if len(winners) == 1:
            return winners[0]
        
        # Tie breaking: choose result > target (higher result)
        winner = max(winners, key=lambda x: x['result'])
        
        return winner
    
    def _adjust_wpn(self, cycle_results: List[Dict], current_wpn: float) -> float:
        """
        Adjust WPN based on conditional differences.
        
        Rules:
        - All Δ_cond < 0 (all too low) → WPN *= 2 (increase)
        - All Δ_cond > 0 (all too high) OR mixed → WPN /= 2 (decrease)
        
        Args:
            cycle_results: List of result dicts from current cycle
            current_wpn: Current WPN value
            
        Returns:
            New WPN value (within bounds)
        """
        all_negative = all(r['delta_cond'] < 0 for r in cycle_results)
        all_positive = all(r['delta_cond'] > 0 for r in cycle_results)
        
        if all_negative:
            # All results too low, increase WPN
            new_wpn = current_wpn * 2
        else:
            # All positive or mixed, decrease WPN
            new_wpn = current_wpn / 2
        
        # Apply bounds
        new_wpn = np.clip(new_wpn, self.wpn_bounds[0], self.wpn_bounds[1])
        
        return new_wpn
    
    def _format_truth_table(self, truth_table: List[Dict]) -> Union[List[Dict], 'pd.DataFrame']:
        """
        Format truth table as DataFrame (if pandas available) or return as list.
        
        Args:
            truth_table: List of truth table entries
            
        Returns:
            DataFrame if pandas available, otherwise list of dicts
        """
        if HAS_PANDAS:
            df = pd.DataFrame(truth_table)
            # Format combo as string for better readability
            df['combo'] = df['combo'].apply(lambda x: str(x))
            return df
        else:
            return truth_table
    
    def _save_truth_table_csv(self, truth_table: List[Dict], filename: str):
        """
        Save truth table to CSV file.
        
        Args:
            truth_table: List of truth table entries
            filename: Output CSV filename
        """
        if HAS_PANDAS:
            df = self._format_truth_table(truth_table)
            df.to_csv(filename, index=False)
            if self.verbose:
                logger.info(f"Truth table saved to {filename}")
        else:
            import csv
            
            if len(truth_table) == 0:
                return
            
            keys = truth_table[0].keys()
            
            with open(filename, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                
                for row in truth_table:
                    # Convert numpy arrays to tuples for CSV writing
                    row_copy = row.copy()
                    if isinstance(row_copy['weights_before'], np.ndarray):
                        row_copy['weights_before'] = tuple(row_copy['weights_before'])
                    writer.writerow(row_copy)
            
            if self.verbose:
                logger.info(f"Truth table saved to {filename}")
    
    def set_tolerance(self, tolerance: float) -> None:
        """
        Update the default tolerance value.
        
        Args:
            tolerance: New tolerance value (must be non-negative)
            
        Raises:
            ValueError: If tolerance < 0
            
        Example:
            >>> search = WeightCombinationSearch(tolerance=2)
            >>> search.set_tolerance(1.0)  # Change default to 1.0
            >>> weights = search.find_optimal_weights([15, 47, -12], target=28)  # Uses 1.0
        """
        if tolerance < 0:
            raise ValueError(f"tolerance must be non-negative, got {tolerance}")
        self.tolerance = tolerance
        if self.verbose:
            logger.info(f"Tolerance updated to {tolerance}")
    
    def set_max_iter(self, max_iter: int) -> None:
        """
        Update the default maximum iterations value.
        
        Args:
            max_iter: New maximum iterations (must be at least 1)
            
        Raises:
            ValueError: If max_iter < 1
            
        Example:
            >>> search = WeightCombinationSearch(max_iter=50)
            >>> search.set_max_iter(100)  # Change default to 100
            >>> weights = search.find_optimal_weights([15, 47, -12], target=28)  # Uses 100
        """
        if max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {max_iter}")
        self.max_iter = max_iter
        if self.verbose:
            logger.info(f"Max iterations updated to {max_iter}")
