"""Overlay for the fixed dog-photo test card. Produces only annotated pixels."""

import numpy as np
from PIL import Image, ImageDraw
from pyzbar.pyzbar import ZBarSymbol, decode


SCAN_WIDTH = 384
CROP_SIZE = 224
MARKER_DATA = b"KH-PREVIEW-1"
BOX_COLOR = (40, 235, 40)
QR_MODEL = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
PHOTO_MODEL = np.array([[264, 11], [496, 11], [496, 243], [264, 243]], dtype=float)
PHOTO_MODEL = (PHOTO_MODEL - (48, 43)) / 168
CROP_TO_QR = np.array([[232 / (168 * CROP_SIZE), 0, PHOTO_MODEL[0, 0]],
                       [0, 232 / (168 * CROP_SIZE), PHOTO_MODEL[0, 1]],
                       [0, 0, 1]])


def quadrilateral_transform(corners):
    system = np.zeros((8, 8))
    target = corners.reshape(-1)
    for index, ((x, y), (u, v)) in enumerate(zip(QR_MODEL, corners)):
        system[2 * index] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        system[2 * index + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
    return np.append(np.linalg.solve(system, target), 1).reshape(3, 3)


class MarkerOverlay:
    def __init__(self, runtime):
        self.runtime = runtime

    def draw(self, image):
        width = min(SCAN_WIDTH, image.width)
        height = round(image.height * width / image.width)
        gray = image.resize((width, height), Image.Resampling.BOX).convert("L")
        codes = decode(gray, symbols=[ZBarSymbol.QRCODE])
        marker = next((code for code in codes if code.data == MARKER_DATA
                       and len(code.polygon) == 4 and code.orientation in ("UP", None)), None)
        if marker is None:
            return False
        corners = np.array(marker.polygon, dtype=float)
        sums = corners.sum(axis=1)
        differences = corners[:, 0] - corners[:, 1]
        order = (sums.argmin(), differences.argmax(), sums.argmax(), differences.argmin())
        if len(set(order)) != 4:
            return False
        corners = corners[list(order)] * [image.width / width, image.height / height]
        try:
            transform = quadrilateral_transform(corners)
        except np.linalg.LinAlgError:
            return False

        points = np.column_stack((PHOTO_MODEL, np.ones(4))) @ transform.T
        if (np.abs(points[:, 2]) < 1e-6).any():
            return False
        boundary = points[:, :2] / points[:, 2:3]
        if (not np.isfinite(boundary).all() or (boundary < 0).any()
                or (boundary >= image.size).any()):
            return False

        inverse_crop = transform @ CROP_TO_QR
        if not np.isfinite(inverse_crop).all() or abs(inverse_crop[2, 2]) < 1e-6:
            return False
        coefficients = tuple((inverse_crop / inverse_crop[2, 2]).ravel()[:8])
        crop = image.transform((CROP_SIZE, CROP_SIZE), Image.Transform.PERSPECTIVE,
                               coefficients, Image.Resampling.BILINEAR)
        outputs = self.runtime.inference(inputs=[np.asarray(crop)[None, ...]])
        if not outputs or outputs[0].size != 1001 or not np.isfinite(outputs[0]).all():
            return False

        vertices = [tuple(point) for point in np.rint(boundary).astype(int)]
        ImageDraw.Draw(image).line(vertices + vertices[:1], fill=BOX_COLOR, width=3)
        return True
