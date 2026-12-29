"""Food-surface estimation placeholder with explicit manual calibration.

Automatic food-surface height from arbitrary phone photos is intentionally not
claimed here. Occlusion, bowl color, food color and camera perspective make
that a separate computer-vision problem requiring labeled data and validation.
"""

def validate_fill_height(fill_height_cm, bowl_depth_cm):
    h, depth = float(fill_height_cm), float(bowl_depth_cm)
    if depth <= 0:
        raise ValueError("Bowl depth must be positive")
    if not 0 < h <= depth:
        raise ValueError("Fill height must be between zero and the bowl depth")
    return h
