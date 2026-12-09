"""Thread-safe YOLO RKNN detector post-processing (zero OpenCV, no global state)."""

import json
import threading
import numpy as np

from lighttrack_control.algorithms.tracking.centroid_tracker import CentroidTracker
from lighttrack_control.infrastructure.inference.rknn_runtime import validate_rknn_outputs

OBJ_THRESH = 0.45
NMS_THRESH = 0.4
IMG_SIZE = 640

CLASSES = (
    "ЧЕЛОВЕК", "ВЕЛОСИПЕД", "МАШИНА", "МОТОЦИКЛ", "САМОЛЕТ", "АВТОБУС", "ПОЕЗД", "ГРУЗОВИК", "ЛОДКА", "СВЕТОФОР",
    "ПРЯМЫЙ ГИДРАНТ", "СТОП-ЗНАК", "Паркометр", "ЛАВКА", "ПТИЦА", "КОШКА", "СОБАКА", "ЛОШАДЬ", "ОВЦА", "КОРОВА",
    "СЛОН", "МЕДВЕДЬ", "ЗЕБРА", "ЖИРАФ", "РЮКЗАК", "ЗОНТ", "СУМКА", "ГАЛСТУК", "ЧЕМОДАН", "ФРИЗБИ",
    "ЛЫЖИ", "СНЕГОВОРОТ", "СПОРТИВНЫЙ ШАР", "Воздушный змей", "БЕЙСБОЛЬНАЯ БИТА", "БЕЙСБОЛЬНАЯ ПЕРЧАТКА", "СКЕЙТБОРД", "СЕРФБОРД",
    "ТЕННИСНАЯ РАКЕТКА", "БАНКА", "ВИНОВАЯ БОТЛЬ", "ЧАШКА", "ВИЛКА", "Нож", "ЛОЖКА", "МИСОЧКА", "БАНАН", "ЯБЛОКО",
    "САНДВИЧ", "АПЕЛЬСИН", "БРОККОЛИ", "МОРКОВЬ", "ГОРЯЧИЙ СОСИСК", "ПИЦЦА", "ПОНЧИК", "ТОРТ", "СТУЛ", "ДИВАН",
    "КОМНАТНОЕ РАСТЕНИЕ", "КРОВАТЬ", "СТОЛ ДЛЯ УЖИНА", "ТУАЛЕТ", "ТЕЛЕВИЗОР", "НОУТБУК", "МЫШЬ", "ПУЛЬТ", "КЛАВИАТУРА", "МОБИЛЬНЫЙ ТЕЛЕФОН",
    "МИКРОВОЛНОВКА", "ДУХОВКА", "ТОСТЕР", "Раковина", "ХОЛОДИЛЬНИК", "КНИГА", "ЧАСЫ", "ВАЗА", "НОЖНИЦЫ", "ПЛЕД",
    "ФЕНИКС", "ЗУБНАЯ ЩЕТКА", "ДЕРЕВО", "ЗДАНИЕ", "ТАНК", "ЛАВ", "СПГ", "АНТИ-ВА", "ФА",
)

_MASKS = ((0, 1, 2), (3, 4, 5), (6, 7, 8))
_ANCHORS = (
    (10, 13), (16, 30), (33, 23),
    (30, 61), (62, 45), (59, 119),
    (116, 90), (156, 198), (373, 326),
)

_default_tracker = CentroidTracker()
_centroid_lock = threading.Lock()


def _update_centroids(tracker, rects):
    with _centroid_lock:
        return {
            object_id: centroid.copy()
            for object_id, centroid in tracker.update(rects).items()
        }


def sigmoid(x):
    clipped = np.clip(np.asarray(x, dtype=np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def xywh2xyxy(x):
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2.0
    y[:, 1] = x[:, 1] - x[:, 3] / 2.0
    y[:, 2] = x[:, 0] + x[:, 2] / 2.0
    y[:, 3] = x[:, 1] + x[:, 3] / 2.0
    return y


def _process_head(head, mask, anchors):
    selected = [_ANCHORS[i] for i in mask] if anchors is None else [anchors[i] for i in mask]
    grid_h, grid_w = map(int, head.shape[0:2])

    box_confidence = np.expand_dims(sigmoid(head[..., 4]), axis=-1)
    box_class_probs = sigmoid(head[..., 5:])
    box_xy = sigmoid(head[..., :2]) * 2.0 - 0.5

    col = np.tile(np.arange(0, grid_w), grid_h).reshape(grid_h, grid_w, 1, 1).repeat(3, axis=-2)
    row = np.tile(np.arange(0, grid_h).reshape(-1, 1), grid_w).reshape(grid_h, grid_w, 1, 1).repeat(3, axis=-2)
    grid = np.concatenate((col, row), axis=-1)
    box_xy = (box_xy + grid) * (IMG_SIZE / grid_h)

    box_wh = np.power(sigmoid(head[..., 2:4]) * 2.0, 2) * selected
    return np.concatenate((box_xy, box_wh), axis=-1), box_confidence, box_class_probs


def _filter_boxes(boxes, box_confidences, box_class_probs):
    boxes = boxes.reshape(-1, 4)
    box_confidences = box_confidences.reshape(-1)
    box_class_probs = box_class_probs.reshape(-1, box_class_probs.shape[-1])

    keep_obj = np.where(box_confidences >= OBJ_THRESH)
    boxes = boxes[keep_obj]
    box_confidences = box_confidences[keep_obj]
    box_class_probs = box_class_probs[keep_obj]
    if boxes.size == 0:
        return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,))

    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    keep_cls = np.where(class_max_score >= OBJ_THRESH)
    return boxes[keep_cls], classes[keep_cls], (class_max_score * box_confidences)[keep_cls]


def _nms_boxes(boxes, scores):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    w = boxes[:, 2] - x1
    h = boxes[:, 3] - y1
    areas = np.maximum(w, 0.0) * np.maximum(h, 0.0)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x1[i] + w[i], x1[rest] + w[rest])
        yy2 = np.minimum(y1[i] + h[i], y1[rest] + h[rest])
        inter = np.maximum(0.0, xx2 - xx1 + 1e-5) * np.maximum(0.0, yy2 - yy1 + 1e-5)
        denom = np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        inds = np.where(inter / denom <= NMS_THRESH)[0]
        order = order[inds + 1]
    return np.array(keep, dtype=int)


def yolo_post_process(input_data):
    boxes_list, classes_list, scores_list = [], [], []
    for head, mask in zip(input_data, _MASKS):
        b, conf, probs = _process_head(head, mask, _ANCHORS)
        b, c, s = _filter_boxes(b, conf, probs)
        if b.size:
            boxes_list.append(b)
            classes_list.append(c)
            scores_list.append(s)

    if not boxes_list:
        return None, None, None

    boxes = xywh2xyxy(np.concatenate(boxes_list))
    classes = np.concatenate(classes_list)
    scores = np.concatenate(scores_list)

    nboxes, nclasses, nscores = [], [], []
    for cls_id in set(classes.tolist()):
        inds = np.where(classes == cls_id)
        b = boxes[inds]
        c = classes[inds]
        s = scores[inds]
        keep = _nms_boxes(b, s)
        nboxes.append(b[keep])
        nclasses.append(c[keep])
        nscores.append(s[keep])

    if not nclasses:
        return None, None, None
    return np.concatenate(nboxes), np.concatenate(nclasses), np.concatenate(nscores)


def _prepare_rgb_640(image, image_ops=None):
    if image_ops is not None:
        rgb = image_ops.convert(image, "BGR2RGB")
        return image_ops.resize(rgb, (IMG_SIZE, IMG_SIZE))
    rgb = np.ascontiguousarray(np.asarray(image)[..., ::-1])
    if rgb.shape[:2] == (IMG_SIZE, IMG_SIZE):
        return rgb
    from PIL import Image

    return np.asarray(Image.fromarray(rgb).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)).copy()


def detect_objects(rknn_model, frame_bgr, *, tracker=None, image_ops=None, output_size=(1280, 720)):
    """Run YOLO inference on one BGR frame and return a JSON payload of detections + centroids."""
    active_tracker = _default_tracker if tracker is None else tracker
    img = _prepare_rgb_640(frame_bgr, image_ops=image_ops)
    raw_outputs = rknn_model.inference(inputs=[img])
    outputs = validate_rknn_outputs(raw_outputs, expected_count=3, model_name="yolo_detector")

    heads = [
        np.transpose(out.reshape([3, -1] + list(out.shape[-2:])), (2, 3, 0, 1))
        for out in outputs[:3]
    ]
    boxes, classes, _scores = yolo_post_process(heads)

    if boxes is None:
        _update_centroids(active_tracker, [])
        return json.dumps([])

    frame_w, frame_h = int(output_size[0]), int(output_size[1])
    scale_x = float(frame_w) / IMG_SIZE
    scale_y = float(frame_h) / IMG_SIZE
    tracked_objects = _update_centroids(active_tracker, [tuple(box) for box in boxes])

    results = []
    for i, box in enumerate(boxes):
        cls_idx = int(classes[i])
        label = CLASSES[cls_idx] if 0 <= cls_idx < len(CLASSES) else str(cls_idx)
        x1, y1, x2, y2 = box
        results.append(
            {
                "label": label,
                "x": float(x1 * scale_x),
                "y": float(y1 * scale_y),
                "w": float((x2 - x1) * scale_x),
                "h": float((y2 - y1) * scale_y),
                "frame_width": frame_w,
                "frame_height": frame_h,
            }
        )
    for object_id, centroid in tracked_objects.items():
        results.append(
            {
                "ID": int(object_id),
                "centroid": [float(centroid[0] * scale_x), float(centroid[1] * scale_y)],
                "frame_width": frame_w,
                "frame_height": frame_h,
            }
        )
    return json.dumps(results)
