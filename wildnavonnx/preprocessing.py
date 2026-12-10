from typing import List, Tuple
import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path

from utils import process_resize

# =============================================================================
# УПРОЩЕННЫЕ СТРУКТУРЫ ДАННЫХ (БЕЗ МОДЕЛИ КАМЕРЫ)
# =============================================================================

@dataclass
class GeoPoint:
    """Географическая точка - берется из CSV"""
    latitude: float
    longitude: float 
    altitude: float

@dataclass
class Orientation:
    """Ориентация - берется из CSV"""
    roll: float
    pitch: float
    yaw: float

@dataclass  
class DroneImage:
    """Дронное изображение - данные из CSV + изображение"""
    image_path: Path
    geo_point: GeoPoint          # ← из CSV: lat, lon, altitude
    camera_orientation: Orientation  # ← из CSV: gimbal_roll, gimbal_pitch, gimbal_yaw
    drone_orientation: Orientation   # ← из CSV: flight_roll, flight_pitch, flight_yaw  
    image: np.ndarray = None     # ← загружается из файла
    
    def load_image(self):
        """Загружает изображение из файла"""
        self.image = cv2.imread(str(self.image_path))
        return self

# =============================================================================
# ФУНКЦИЯ ДЛЯ СОЗДАНИЯ DRONEIMAGE ИЗ CSV ДАННЫХ
# =============================================================================

def create_drone_image_from_csv(row, photo_path):
    """
    Создает DroneImage из строки CSV
    """
    return DroneImage(
        image_path=photo_path / row[0],  # filename
        geo_point=GeoPoint(
            latitude=float(row[1]),      # lat
            longitude=float(row[2]),     # lon  
            altitude=float(row[3])       # altitude
        ),
        camera_orientation=Orientation(
            roll=float(row[4]),          # Gimball_Roll
            pitch=float(row[6]),         # Gimball_Pitch
            yaw=float(row[5])            # Gimball_Yaw
        ),
        drone_orientation=Orientation(
            roll=float(row[7]),          # Flight_Roll
            pitch=float(row[9]),         # Flight_Pitch
            yaw=float(row[8])            # Flight_Yaw
        )
    ).load_image()

def rotation_matrix_from_angles(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    Compute the rotation matrix from the roll, pitch, and yaw angles.
    """
    from scipy.spatial.transform import Rotation
    r = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()
    return r

class QueryProcessor:
    """Class to process the query image.

    Parameters
    ----------
    processings : List[str], optional
        the list of processings to apply to the query image, by default None
    size : Tuple[int, int], optional
        the size of the query image, by default None
    """

    def __init__(
        self,
        processings: List[str] = None,
        size: Tuple[int, int] = None,
    ) -> None:
        self.size = size
        self.fcts = {
            "resize": self.resize_image,
            "warp": self.warp_image,
        }
        self.processings = processings

    def __call__(self, query: DroneImage) -> DroneImage:
        """
        Process the query image.
        """
        if self.processings is None:
            return query
        for processing in self.processings:
            if processing in self.fcts:
                query = self.fcts[processing](query)
        return query

    def resize_image(self, query: DroneImage) -> DroneImage:
        """Resize the query image.

        If the size is provided, the query image is resized to the given size.
        """
        image = query.image
        if self.size is not None:
            height, width = image.shape[:2]
            new_width, new_height = process_resize(width, height, self.size)
            resized_image = cv2.resize(
                image, (new_width, new_height), interpolation=cv2.INTER_AREA
            )
            query.image = resized_image

        return query
    
    def warp_image(self, query: DroneImage) -> DroneImage:
        """Warp the query image so that it is aligned with the satellite image.

        Parameters
        ----------
        query : DroneImage
            the drone image to be warped

        Returns
        -------
        DroneImage
            the warped query image
        """
        width, height = query.image.shape[1], query.image.shape[0]

        # Матрицы поворота по рысканию дрона и подвеса (R_drone @ R_gimbal суммирует углы,
        # не сокращая R_gimbal в отличие от R_gimbal^-1 @ R_drone @ R_gimbal)
        R_gimbal = rotation_matrix_from_angles(
            roll=0,
            pitch=0,
            yaw=query.camera_orientation.yaw,
        )
        R_drone = rotation_matrix_from_angles(
            roll=0,
            pitch=0,
            yaw=query.drone_orientation.yaw,
        )
        R_target = rotation_matrix_from_angles(0, 0, 0)

        transformation_matrix = np.linalg.inv(R_target) @ R_drone @ R_gimbal

        # Преобразуем в 2D гомографию поворота
        transformation_matrix = np.vstack([
            np.hstack([transformation_matrix[:2, :2], np.zeros((2, 1))]),
            [0, 0, 1]
        ])

        # define homogeneous coordinates of the image corners
        corners = np.array(
            [
                [0, 0, 1],
                [width - 1, 0, 1],
                [width - 1, height - 1, 1],
                [0, height - 1, 1],
            ]
        ).T

        # apply the transformation to the corners
        warped_corners = transformation_matrix @ corners

        # normalize the coordinates by the third component
        warped_corners /= warped_corners[2]

        # remove the third component
        warped_corners = warped_corners[:2].T

        # move corners to the origin
        warped_corners -= warped_corners.min(axis=0)

        # remove the third component from corners
        corners = corners[:2].T

        # cast to float32
        corners = corners.astype(np.float32)
        warped_corners = warped_corners.astype(np.float32)

        # compute the transformation matrix
        dst = cv2.getPerspectiveTransform(corners, warped_corners)

        # compute new image size - делаем квадрат
        max_size = max(1, int(np.ceil(warped_corners.max(axis=0).max())))
        new_size = (max_size, max_size)  # квадрат

        # Создаем черное квадратное изображение
        warped_image = np.zeros((new_size[1], new_size[0], 3), dtype=np.uint8)
        
        # Вычисляем смещение для центрирования
        warped_without_padding = cv2.warpPerspective(query.image, dst, (max_size, max_size))
        
        # Находим bounding box ненулевой области
        gray = cv2.cvtColor(warped_without_padding, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Находим bounding box самого большого контура
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Вычисляем смещение для центрирования
            offset_x = (new_size[0] - w) // 2 - x
            offset_y = (new_size[1] - h) // 2 - y
            
            # Создаем матрицу переноса
            translation_matrix = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
            
            # Применяем перенос
            warped_image = cv2.warpAffine(warped_without_padding, translation_matrix, new_size)
        else:
            # Если не нашли контуров, используем исходное преобразование
            warped_image = warped_without_padding

        query.image = warped_image
        return query

# =============================================================================
# ФУНКЦИЯ ДЛЯ ЗАМЕНЫ КОРРЕКЦИИ
# =============================================================================

def apply_advanced_correction(drone_image, photo):
    """
    Применяет продвинутую коррекцию через QueryProcessor
    """
    try:
        # Создаем DroneImage
        processed_drone_image = DroneImage(
            image_path=drone_image.filename,
            geo_point=GeoPoint(
                drone_image.latitude, 
                drone_image.longitude, 
                drone_image.altitude
            ),
            camera_orientation=Orientation(
                drone_image.gimball_roll, 
                drone_image.gimball_pitch, 
                drone_image.gimball_yaw
            ),
            drone_orientation=Orientation(
                drone_image.flight_roll, 
                drone_image.flight_pitch, 
                drone_image.flight_yaw
            ),
            image=photo
        )
        
        # Обработка только геометрической коррекцией
        processor = QueryProcessor(
            processings=["warp"]  # ТОЛЬКО геометрическая коррекция
        )
        
        processed_drone = processor(processed_drone_image)
        
        return (
            processed_drone.image,
            processed_drone.camera_orientation.yaw + processed_drone.drone_orientation.yaw,
            True  # success
        )
        
    except Exception as e:
        print(f" Advanced correction failed: {e}")
        # Fallback на базовую коррекцию (функция определена в этом модуле)
        corrected, yaw = correct_drone_orientation(
            photo,
            gimbal_yaw=drone_image.gimball_yaw,
            flight_yaw=drone_image.flight_yaw,
            pitch=drone_image.gimball_pitch,
            roll=drone_image.gimball_roll,
            pad_to_square=True,
        )
        return corrected, yaw, False  # used fallback
    
def correct_drone_orientation(photo, gimbal_yaw, flight_yaw, pitch=0, roll=0, yaw_offset=0, pad_to_square=False):
    """
    Корректирует ориентацию дронового кадра на основе данных ориентации камеры и дрона.

    Аргументы:
        photo (np.ndarray): исходное изображение (OpenCV BGR).
        gimbal_yaw (float): поворот камеры вокруг вертикальной оси (в градусах).
        flight_yaw (float): курс дрона (в градусах, относительно севера).
        pitch (float): наклон камеры вверх/вниз (по умолчанию 0).
        roll (float): наклон камеры влево/вправо (по умолчанию 0).
        yaw_offset (float): ручная поправка угла (например, 15°, если известна системная ошибка).
        pad_to_square (bool): дополнять ли результат до квадрата для совместимости с 640x640 ONNX.

    Возвращает:
        corrected_photo (np.ndarray): скорректированное изображение.
        total_yaw (float): применённый угол коррекции (в градусах).
    """

    # --- 1. Общий угол ориентации ---
    total_yaw = gimbal_yaw + flight_yaw + yaw_offset

    # --- 2. Коррекция только по yaw (пока что без pitch/roll) ---
    (h, w) = photo.shape[:2]
    if pad_to_square:
        side = int(np.ceil(np.hypot(w, h)))
        canvas = np.zeros((side, side, photo.shape[2]), dtype=photo.dtype) if photo.ndim == 3 else np.zeros((side, side), dtype=photo.dtype)
        y0 = (side - h) // 2
        x0 = (side - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = photo
        center = (side / 2.0, side / 2.0)
        rotation_matrix = cv2.getRotationMatrix2D(center, -total_yaw, 1.0)
        corrected = cv2.warpAffine(canvas, rotation_matrix, (side, side), flags=cv2.INTER_LINEAR)
    else:
        center = (w / 2.0, h / 2.0)
        rotation_matrix = cv2.getRotationMatrix2D(center, -total_yaw, 1.0)
        corrected = cv2.warpAffine(photo, rotation_matrix, (w, h), flags=cv2.INTER_LINEAR)

    return corrected, total_yaw