"""Calibration file access kept outside the estimation algorithm."""


def load_calibration(path):
    import yaml

    with open(path) as source:
        data = yaml.safe_load(source)
    if not isinstance(data, dict):
        raise ValueError(f"Calibration must be a mapping: {path}")
    for section, keys in (
        ("projection_parameters", ("cx", "cy", "fx", "fy")),
        ("distortion_parameters", ("k1", "k2", "p1", "p2", "k3")),
    ):
        values = data.get(section)
        if not isinstance(values, dict) or any(key not in values for key in keys):
            raise ValueError(f"Calibration is missing {section} values: {path}")
    for name in ("image_width", "image_height"):
        if not isinstance(data.get(name), (int, float)) or data[name] <= 0:
            raise ValueError(f"Calibration needs a positive {name}: {path}")
    return data
