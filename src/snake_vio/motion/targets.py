"""Targets only; actual states must always be read from the articulation."""
import numpy as np


def targets(config, names, time_s, limits):
    result = np.full(len(names), float(config.get("target_rad", 0.)))
    if config["mode"] == "sinusoid":
        index = names.index(config["joint"])
        result[index] = config["offset_rad"] + config["amplitude_rad"] * np.sin(2 * np.pi * config["frequency_hz"] * time_s)
    elif config["mode"] != "position_drive":
        raise ValueError(f"Unsupported motion mode: {config['mode']}")
    for name, value in zip(names, result):
        low, high = limits[name]
        if not low <= value <= high:
            raise ValueError(f"{name}: target outside audited limits")
    return result
