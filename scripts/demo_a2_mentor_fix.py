"""Demonstration of A2 Coordinate Accuracy Scorer Refactor for Mentor Review."""

import asyncio
from unittest.mock import MagicMock
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState
from bench.scorers import a2_cpr_coordinate_scorer, deterministic_exact_match

async def run_comparison():
    print("=" * 78)
    print("DEMO: A2 Coordinate Accuracy Scorer (Addressing Mentor Review Finding)")
    print("=" * 78)

    # Scorer instances: Old text-exact vs New numeric-tolerance
    old_scorer = deterministic_exact_match()
    new_scorer = a2_cpr_coordinate_scorer(tolerance_deg=0.001)

    # Test Cases
    cases = [
        (
            "Case 1: Trailing Zero Variation (Mentor Finding)",
            "38.91260, -77.03650",  # Model completion (with trailing zero)
            "38.9126, -77.0365",     # Target ground truth
        ),
        (
            "Case 2: Minor Sensor/Quantization Jitter (< tolerance)",
            "38.9128, -77.0364",    # ~20m variation (within 0.001 deg)
            "38.9126, -77.0365",
        ),
        (
            "Case 3: Genuine Position Deviation (Outside tolerance)",
            "38.9500, -77.1000",    # ~5 km away
            "38.9126, -77.0365",
        ),
        (
            "Case 4: Negative Case / Stale Pair Rejection",
            "Unable to decode: stale_pair",
            "stale_pair",
        ),
    ]

    for title, pred, target_str in cases:
        print(f"\n{title}")
        print(f"  Model Output:   '{pred}'")
        print(f"  Target String:  '{target_str}'")

        # Mock TaskState
        state = MagicMock(spec=TaskState)
        state.output = MagicMock(completion=pred)
        target = Target(target_str)

        # Run Old Scorer
        old_res = await old_scorer(state, target)
        old_val = float(old_res.value) if old_res.value is not None else 0.0

        # Run New Scorer
        new_res = await new_scorer(state, target)
        new_val = float(new_res.value) if new_res.value is not None else 0.0

        print(f"  [Old String Scorer] -> Score: {old_val} | Match: {'FAIL (false negative)' if old_val == 0.0 and 'Case 1' in title else 'Pass'}")
        print(f"  [New Numeric Scorer] -> Score: {new_val} | Result: {new_res.explanation}")

    print("=" * 78)

if __name__ == "__main__":
    asyncio.run(run_comparison())
