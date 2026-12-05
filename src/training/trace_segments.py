"""Combine the rectangular portions of a trace across curriculum changes."""

import numpy as np


def join_segments(
    segments: list[dict[str, np.ndarray]],
    optional: tuple[tuple[str, ...], ...],
) -> dict[str, np.ndarray]:
    """Keep groups with different coverage or coordinates in their segments."""
    shared = set.intersection(*(set(segment) for segment in segments))
    coordinates = {"columns", "eval_levels", "eval_difficulties", "eval_names"}
    for group in optional:
        changed = any(
            key in coordinates
            and key in shared
            and any(
                not np.array_equal(segment[key], segments[0][key])
                for segment in segments[1:]
            )
            for key in group
        )
        if changed or not shared.issuperset(group):
            shared.difference_update(group)
    if "eval_levels" not in shared:
        shared.discard("eval_episode_iteration")
    if "rows" not in shared:
        shared.difference_update(("promote", "demote", "top_reset"))
    result = {}
    for key in shared - {"meta", "eval_names", "eval_values"}:
        values = [segment[key] for segment in segments]
        result[key] = (
            values[0] if key in coordinates else np.concatenate(values)
        )
    # Segments without an eval have no metric names yet.
    evaluated = [s for s in segments if len(s["eval_iteration"])] or segments[
        :1
    ]
    result["eval_names"] = evaluated[0]["eval_names"]
    result["eval_values"] = np.concatenate(
        [s["eval_values"] for s in evaluated]
    )
    result["meta"] = segments[-1]["meta"]
    offset = 0
    for i, segment in enumerate(segments):
        prefix = f"segment_{i}/"
        result[prefix + "start"] = np.array(offset)
        offset += len(segment["replay"])
        for key in (segment.keys() - shared) | {"meta"}:
            result[prefix + key] = segment[key]
    return result
