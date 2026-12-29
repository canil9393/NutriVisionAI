"""Helpers for basic scale calibration from a known-size reference marker."""

def pixels_per_cm(measured_marker_pixels, real_marker_cm):
    """Return px/cm from a marker measured in the same image plane."""
    px = float(measured_marker_pixels)
    cm = float(real_marker_cm)
    if px <= 0 or cm <= 0:
        raise ValueError("Marker pixel length and real length must be positive")
    return px / cm


def pixels_to_cm(pixel_distance, px_per_cm):
    scale = float(px_per_cm)
    if scale <= 0:
        raise ValueError("px_per_cm must be positive")
    return float(pixel_distance) / scale
