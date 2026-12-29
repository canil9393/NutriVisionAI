"""Load configurable food bulk-density assumptions (g/mL)."""
import json


def load_densities(path):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("densities_g_per_ml", {})


def get_density(food_label, density_table):
    key = "".join(ch for ch in str(food_label).lower() if ch.isalnum())
    aliases = {"plainrice": "rice", "whiterice": "rice", "chapathi": "chapati"}
    key = aliases.get(key, key)
    value = density_table.get(key)
    if value is None:
        return None
    value = float(value)
    return value if value > 0 else None
