"""Verification and Team Demo: A2 Numeric Coordinate Accuracy Scorer."""

import asyncio
from unittest.mock import MagicMock
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState
from bench.scorers import a2_cpr_coordinate_scorer


async def run_team_demo():
    print("=" * 80)
    print("DEMO: A2 Coordinate Accuracy Scorer (Verification & Evaluation)")
    print("=" * 80)

    accuracy_scorer = a2_cpr_coordinate_scorer(tolerance_deg=0.001)

    cases = [
        {
            "title": "Case 1: Trailing Zero Discrepancy (Mentor Review Finding)",
            "pred": "38.91260, -77.03650",
            "target": "38.9126, -77.0365",
            "note": "Mathematically identical; parses coordinates and evaluates tolerance.",
        },
        {
            "title": "Case 2: Minor Sensor Jitter (Inside 0.001° ~60m Tolerance)",
            "pred": "38.9128, -77.0364",
            "target": "38.9126, -77.0365",
            "note": "Deviation within allowed tolerance; awards full 1.0 credit.",
        },
        {
            "title": "Case 3: Significant Drift (Outside Tolerance, Proportional Penalty)",
            "pred": "38.9160, -77.0400",
            "target": "38.9126, -77.0365",
            "note": "Deviation exceeds 0.001°; scales score proportionally down.",
        },
        {
            "title": "Case 4: Gross Position Error (Completely Off-Target)",
            "pred": "40.7128, -74.0060",
            "target": "38.9126, -77.0365",
            "note": "Gross positional error; awards 0.0 credit.",
        },
        {
            "title": "Case 5: Stale-Pair / Invalid-Frame Rejection Target",
            "pred": "Decoded result: stale_pair",
            "target": "stale_pair",
            "note": "Preserves negative rejection target logic per A2 specification.",
        },
    ]

    for item in cases:
        print(f"\n--> {item['title']}")
        print(f"    Note:           {item['note']}")
        print(f"    Model Output:   '{item['pred']}'")
        print(f"    Ground Truth:   '{item['target']}'")

        state = MagicMock(spec=TaskState)
        state.output = MagicMock(completion=item["pred"])
        target = Target(item["target"])

        res = await accuracy_scorer(state, target)
        score_val = float(res.value) if res.value is not None else 0.0

        meta = res.metadata or {}
        dist_info = (
            f"dist_err={meta.get('dist_error', 0.0):.5f}°"
            if "dist_error" in meta
            else f"dLat={meta.get('lat_error', 0.0):.5f}°, dLon={meta.get('lon_error', 0.0):.5f}°"
            if "lat_error" in meta
            else "N/A"
        )

        verdict = "PASS" if score_val == 1.0 else ("PARTIAL" if score_val > 0.0 else "FAIL")

        print(f"    Verdict:        {verdict}")
        print(f"    Score:          {score_val}")
        print(f"    Error:          {dist_info}")
        print(f"    Explanation:    {res.explanation}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    asyncio.run(run_team_demo())
