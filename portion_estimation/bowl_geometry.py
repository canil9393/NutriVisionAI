"""Simple circular-bowl geometry. Dimensions are measured in centimetres."""
import json
import math
from pathlib import Path


def load_profiles(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    profiles = data.get("profiles", {})
    if not profiles:
        raise ValueError("No bowl profiles configured in bowl_profiles.json")
    return profiles


def _radius_at_height(profile, height_cm):
    """Linearly interpolate bowl inner radius at height from the base."""
    points = sorted(profile["radius_profile_cm"], key=lambda p: float(p["height_cm"]))
    h = float(height_cm)
    if h <= float(points[0]["height_cm"]):
        return float(points[0]["radius_cm"])
    if h >= float(points[-1]["height_cm"]):
        return float(points[-1]["radius_cm"])
    for left, right in zip(points, points[1:]):
        h0, h1 = float(left["height_cm"]), float(right["height_cm"])
        if h0 <= h <= h1:
            r0, r1 = float(left["radius_cm"]), float(right["radius_cm"])
            if h1 == h0:
                return r0
            t = (h - h0) / (h1 - h0)
            return r0 + t * (r1 - r0)
    return float(points[-1]["radius_cm"])


def estimate_volume_ml(profile, fill_height_cm, step_cm=0.1):
    """Estimate filled volume by summing thin circular slices.

    Since 1 cm^3 equals 1 mL, the returned cubic centimetres are mL.
    Assumes food fills the bowl's circular cross-section uniformly up to
    fill_height_cm. It does not model a domed/uneven surface or air gaps.
    """
    max_height = float(profile["max_height_cm"])
    h = float(fill_height_cm)
    if h <= 0:
        raise ValueError("fill_height_cm must be greater than zero")
    if h > max_height:
        raise ValueError(f"Fill height ({h}) exceeds bowl profile depth ({max_height} cm)")
    if step_cm <= 0:
        raise ValueError("step_cm must be positive")
    n = max(1, math.ceil(h / step_cm))
    dz = h / n
    volume_cm3 = 0.0
    for i in range(n):
        mid_h = (i + 0.5) * dz
        r = _radius_at_height(profile, mid_h)
        volume_cm3 += math.pi * r * r * dz
    return float(volume_cm3)
