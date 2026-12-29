"""Convert estimated volume to mass and nutrition."""

def estimate_mass_g(volume_ml, density_g_per_ml):
    volume, density = float(volume_ml), float(density_g_per_ml)
    if volume < 0 or density <= 0:
        raise ValueError("Volume must be non-negative and density must be positive")
    return volume * density


def nutrition_for_mass(per_100g_values, mass_g):
    """Scale (kcal, protein, carbs, fat) values from per 100 g to mass_g."""
    if len(per_100g_values) != 4:
        raise ValueError("Expected four values: kcal, protein, carbs, fat")
    factor = float(mass_g) / 100.0
    return tuple(float(value) * factor for value in per_100g_values)
