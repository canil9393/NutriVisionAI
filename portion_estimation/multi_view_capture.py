"""Validation helpers for paired top/side images."""
from PIL import Image


def validate_image_upload(uploaded_file):
    if uploaded_file is None:
        return False, "Image is required."
    try:
        image = Image.open(uploaded_file)
        image.verify()
        return True, "Image is readable."
    except Exception as exc:
        return False, f"Image is not readable: {exc}"
