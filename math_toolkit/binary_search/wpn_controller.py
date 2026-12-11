"""WPN factor proposal for WCS-A (research implementation).

A fixed mask and fixed baseline weights imply the affine equation
R(q) = R0 + (q-1) C. The adaptive policy brackets the root geometrically,
then bisects, without modifying the baseline. The final numerical analytic
correction is an optional accuracy safeguard, not an optimization theorem.

The geometric policy uses only powers of two and their reciprocals. For both
policies, this module proposes candidates; WeightCombinationSearch evaluates
and commits the ordinary one-WPN-per-cycle truth table.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class FactorProposal:
    q: float
    mask: tuple[bool, ...]
    estimated_result: float
    error: float
    slope: float
    method: str
    probes: int


class WPNController:
    def __init__(self, *, allow_negative_wpn: bool = False,
                 q_bounds: tuple[float, float] = (-math.inf, math.inf),
                 min_abs: float = 2.0**-40, max_abs: float = 2.0**40,
                 bisection_steps: int = 56, geometric_steps: int = 18):
        if not isinstance(allow_negative_wpn, bool):
            raise ValueError('allow_negative_wpn must be bool')
        if (len(q_bounds) != 2 or math.isnan(q_bounds[0]) or math.isnan(q_bounds[1])
                or q_bounds[0] >= q_bounds[1]):
            raise ValueError('q_bounds invalid')
        if not (math.isfinite(min_abs) and math.isfinite(max_abs)
                and 0 < min_abs < 1 < max_abs):
            raise ValueError('Require 0 < min_abs < 1 < max_abs')
        if bisection_steps < 1 or geometric_steps < 1:
            raise ValueError('steps must be positive')
        self.allow_negative_wpn = allow_negative_wpn
        self.q_bounds = (float(q_bounds[0]), float(q_bounds[1]))
        self.min_abs = min_abs
        self.max_abs = max_abs
        self.bisection_steps = bisection_steps
        self.geometric_steps = geometric_steps

    def allowed_intervals(self) -> list[tuple[float, float]]:
        lo, hi = self.q_bounds
        ranges = []
        positive = (max(self.min_abs, lo), min(self.max_abs, hi))
        if positive[0] <= positive[1]:
            ranges.append(positive)
        if self.allow_negative_wpn:
            negative = (max(-self.max_abs, lo), min(-self.min_abs, hi))
            if negative[0] <= negative[1]:
                ranges.append(negative)
        return ranges

    def allowed(self, q: float) -> bool:
        return (math.isfinite(q) and q != 0.0
                and any(lo <= q <= hi for lo, hi in self.allowed_intervals()))

    @staticmethod
    def _score(r0: float, slope: float, q: float) -> float:
        return r0 + (q - 1.0) * slope

    def _bisect_factor(self, r0: float, slope: float, target: float,
                       desired: float, lo: float, hi: float) -> tuple[float, int, str]:
        """Geometric bracketing on |q| then bisection at fixed state/mask."""
        if not (lo <= desired <= hi):
            return min(max(desired, lo), hi), 0, 'bounded'
        if desired == lo or desired == hi:
            return desired, 0, 'boundary'
        mag = abs(desired)
        exponent = math.floor(math.log2(mag))
        mlo = math.ldexp(1.0, exponent)
        mhi = mlo * 2.0
        if desired > 0:
            low, high = max(lo, mlo), min(hi, mhi)
        else:
            low, high = max(lo, -mhi), min(hi, -mlo)
        if low > desired or desired > high:
            low, high = lo, hi
        fl = self._score(r0, slope, low) - target
        fh = self._score(r0, slope, high) - target
        if fl * fh > 0:
            # Rounding or bounds prevented bracketing: analytic projection.
            return desired, 0, 'analytic_projection'
        q = desired
        probes = 0
        for _ in range(self.bisection_steps):
            mid = low + (high - low) / 2.0
            if mid == low or mid == high:
                break
            fm = self._score(r0, slope, mid) - target
            probes += 1
            q = mid
            if fm == 0:
                break
            if (fl <= 0 <= fm) or (fl >= 0 >= fm):
                high, fh = mid, fm
            else:
                low, fl = mid, fm
        # Analytic candidate can remove residual floating-point rounding.
        if abs(self._score(r0, slope, desired) - target) < abs(self._score(r0, slope, q) - target):
            q = desired
            return q, probes, 'bracket_bisect_analytic_correction'
        return q, probes, 'bracket_bisect'

    def proposals_for_mask(self, *, mask: Sequence[bool],
                           r0: float, slope: float, target: float,
                           strategy: str = 'adaptive') -> list[FactorProposal]:
        if not math.isfinite(slope) or not math.isfinite(r0):
            return []
        intervals = self.allowed_intervals()
        if strategy not in ('adaptive', 'geometric'):
            raise ValueError("strategy must be 'adaptive' or 'geometric'")
        if strategy == 'geometric':
            factors = [1.0]
            for k in range(1, self.geometric_steps + 1):
                factors.extend((2.0**k, 2.0**-k))
                if self.allow_negative_wpn:
                    factors.extend((-2.0**k, -2.0**-k))
            if self.allow_negative_wpn:
                factors.append(-1.0)
            return [FactorProposal(q, tuple(mask), self._score(r0,slope,q),
                                   abs(self._score(r0,slope,q)-target), slope,
                                   'geometric_grid', 1)
                    for q in factors if self.allowed(q) and math.isfinite(self._score(r0,slope,q))]
        if slope == 0:
            # Cannot change the result with this mask; retain neutral factor.
            factors = [1.0] if self.allowed(1.0) else []
            return [FactorProposal(q, tuple(mask), r0, abs(r0-target), 0., 'zero_slope', 0)
                    for q in factors]
        root = 1.0 + (target-r0) / slope
        if not math.isfinite(root):
            root = math.copysign(self.max_abs, root)
        out = []
        for lo, hi in intervals:
            desired = min(max(root, lo), hi)
            q, probes, method = self._bisect_factor(r0,slope,target,desired,lo,hi)
            score = self._score(r0, slope, q)
            if self.allowed(q) and math.isfinite(score):
                out.append(FactorProposal(q,tuple(mask),score,abs(score-target),slope,method,probes))
        return out

    def choose(self, *, coefficients: Sequence[float], weights: Sequence[float],
               target: float, masks: Sequence[Sequence[bool]],
               strategy: str = 'adaptive', late_initialization: bool = False,
               late_base: float = 1.0) -> tuple[FactorProposal | None, dict]:
        """Best predicted (mask,q), assessed at unchanged weights.

        A mask with a zero weight has no effect unless late initialization
        is enabled. In that case the affine slope contains late_base in place
        of zero and r0 is adjusted because activation occurs at q=1 too.
        """
        r0 = math.fsum(float(a)*float(w) for a,w in zip(coefficients,weights))
        proposals_count = 0
        bisect_count = 0
        best = None
        for mask in masks:
            slope = 0.0
            baseline_shift = 0.0
            for a, w, bit in zip(coefficients, weights, mask):
                if bit:
                    if w != 0.0:
                        slope += float(a)*float(w)
                    elif late_initialization:
                        slope += float(a)*late_base
                        baseline_shift += float(a)*late_base
            # When late init, R(q)= (R0-baseline_shift) + (q-1)*slope + baseline_shift.
            # Equivalently: R(q) = R0 + (q-1)*slope + baseline_shift.
            effective_base = r0 + baseline_shift
            if slope == 0.0 and baseline_shift == 0.0:
                continue
            for proposal in self.proposals_for_mask(mask=mask, r0=effective_base,
                                                    slope=slope, target=target,
                                                    strategy=strategy):
                proposals_count += 1
                bisect_count += proposal.probes
                # Favor accuracy, then few selected bits and a factor near unity.
                magnitude_tie = abs(math.log2(abs(proposal.q))) if proposal.q else math.inf
                key = (proposal.error, sum(bool(x) for x in mask), magnitude_tie,
                       proposal.q < 0, tuple(bool(x) for x in mask))
                if best is None or key < best[0]:
                    best = (key, proposal)
        return (None if best is None else best[1],
                {'proposals_tested': proposals_count,
                 'bisection_probes': bisect_count,
                 'baseline_result': r0,
                 'strategy': strategy})
