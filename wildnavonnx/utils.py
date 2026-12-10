# Utils for LightGlue Model
import time
import numpy as np
import cv2
import csv

import matplotlib
matplotlib.use('Agg')


def make_matching_plot_fast(image0, image1, kpts0, kpts1, mkpts0,
                            mkpts1, color, text, path=None,
                            show_keypoints=False, margin=10,
                            opencv_display=False, opencv_title='',
                            small_text=None):
    if small_text is None:
        small_text = []

    # Конвертируем в цветное если нужно
    if len(image0.shape) == 2:
        image0 = np.stack([image0]*3, -1)
    if len(image1.shape) == 2:
        image1 = np.stack([image1]*3, -1)

    H0, W0 = image0.shape[:2]
    H1, W1 = image1.shape[:2]

    H, W = max(H0, H1), W0 + W1 + margin

    # Создаем выходное изображение
    out = 255*np.ones((H, W, 3), np.uint8)
    out[:H0, :W0] = image0
    out[:H1, W0+margin:] = image1

    if show_keypoints:
        kpts0, kpts1 = np.round(kpts0).astype(int), np.round(kpts1).astype(int)
        white = (255, 255, 255)
        black = (0, 0, 0)
        for x, y in kpts0:
            cv2.circle(out, (x, y), 2, black, -1, lineType=cv2.LINE_AA)
            cv2.circle(out, (x, y), 1, white, -1, lineType=cv2.LINE_AA)
        for x, y in kpts1:
            cv2.circle(out, (x + margin + W0, y), 2, black, -1,
                       lineType=cv2.LINE_AA)
            cv2.circle(out, (x + margin + W0, y), 1, white, -1,
                       lineType=cv2.LINE_AA)

    mkpts0, mkpts1 = np.round(mkpts0).astype(int), np.round(mkpts1).astype(int)
    color_arr = np.asarray(color) if color is not None else np.array([])

    # Рисуем линии только если есть совпадения, но НЕ выходим до отрисовки текста и сохранения
    if len(mkpts0) > 0 and color_arr.size > 0:
        for i, ((x0, y0), (x1, y1)) in enumerate(zip(mkpts0, mkpts1)):
            if color_arr.ndim == 2 and color_arr.shape[1] >= 3:
                confidence = float(color_arr[i, 0])
            else:
                confidence = float(color_arr[i]) if i < len(color_arr) else 0.5

            if confidence > 1.0:
                confidence = confidence / 255.0
            confidence = float(np.clip(confidence, 0.0, 1.0))

            if confidence < 0.5:
                r = 255
                g = int(255 * (confidence * 2))
                b = 0
            else:
                r = int(255 * (1 - (confidence - 0.5) * 2))
                g = 255
                b = 0

            line_color = (b, g, r)

            cv2.line(out, (x0, y0), (x1 + margin + W0, y1),
                     color=line_color, thickness=1, lineType=cv2.LINE_AA)
            cv2.circle(out, (x0, y0), 3, line_color, -1, lineType=cv2.LINE_AA)
            cv2.circle(out, (x1 + margin + W0, y1), 3, line_color, -1,
                       lineType=cv2.LINE_AA)

    # Scale factor for consistent visualization across scales.
    sc = min(H / 640., 2.0)

    # Big text.
    Ht = int(30 * sc)  # text height
    txt_color_fg = (255, 255, 255)
    txt_color_bg = (0, 0, 0)
    for i, t in enumerate(text):
        cv2.putText(out, t, (int(8*sc), Ht*(i+1)), cv2.FONT_HERSHEY_DUPLEX,
                    1.0*sc, txt_color_bg, 2, cv2.LINE_AA)
        cv2.putText(out, t, (int(8*sc), Ht*(i+1)), cv2.FONT_HERSHEY_DUPLEX,
                    1.0*sc, txt_color_fg, 1, cv2.LINE_AA)

    # Small text.
    Ht = int(18 * sc)  # text height
    for i, t in enumerate(reversed(small_text)):
        cv2.putText(out, t, (int(8*sc), int(H-Ht*(i+.6))), cv2.FONT_HERSHEY_DUPLEX,
                    0.5*sc, txt_color_bg, 2, cv2.LINE_AA)
        cv2.putText(out, t, (int(8*sc), int(H-Ht*(i+.6))), cv2.FONT_HERSHEY_DUPLEX,
                    0.5*sc, txt_color_fg, 1, cv2.LINE_AA)

    if path is not None:
        cv2.imwrite(str(path), out)

    if opencv_display:
        cv2.imshow(opencv_title, out)
        cv2.waitKey(1)

    return out

def process_resize(w, h, resize):
    if not (len(resize) > 0 and len(resize) <= 2):
        raise ValueError(f"Invalid resize parameter: {resize}")

    if len(resize) == 1 and resize[0] > -1:
        scale = resize[0] / max(h, w)
        w_new, h_new = int(round(w*scale)), int(round(h*scale))
    elif len(resize) == 1 and resize[0] == -1:
        w_new, h_new = w, h
    else:  # len(resize) == 2:
        w_new, h_new = resize[0], resize[1]

    # Проверяем что размеры положительные
    if w_new <= 0 or h_new <= 0:
        raise ValueError(f"Invalid resize result: {w_new}x{h_new}")

    # Issue warning if resolution is too small or too large.
    if max(w_new, h_new) < 160:
        print('Warning: input resolution is very small, results may vary')
    elif max(w_new, h_new) > 2000:
        print('Warning: input resolution is very large, results may vary')

    return w_new, h_new




def measure_processing_time():
    """Таймер для измерения времени обработки одного дронового снимка"""
    start_time = time.time()

    def get_elapsed_time():
        return time.time() - start_time

    return get_elapsed_time

class UniversalTileSystem:
    """Универсальная система для работы с тайлами с адаптивным расширением зоны поиска"""
    def __init__(self):
        self.grid_width = None
        self.grid_height = None
        self.current_tile = None
        self.confidence_count = 0
        self.confidence_threshold = 1
        self.search_radius = 1  # начальный радиус поиска
        self.max_search_radius = None  # максимальный радиус (вся карта)
        self.consecutive_failures = 0  # счетчик последовательных неудач
        self.max_failures_before_expand = 1  # неудач перед расширением
        self.initialized_from_gps = False


    def initialize_from_gps(self, latitude, longitude, geo_images_list):
        """Инициализирует систему тайлов из GPS координат дрона"""
        #print(f" Initializing from GPS: ({latitude}, {longitude})")
        
        # Ищем тайл, содержащий эти координаты
        for geo_img in geo_images_list:
            top_lat, top_lon = geo_img.top_left_coord
            bottom_lat, bottom_lon = geo_img.bottom_right_coord
            
            # Проверяем, попадают ли координаты в границы тайла
            if (bottom_lat <= latitude <= top_lat and 
                top_lon <= longitude <= bottom_lon):
                
                self.current_tile = geo_img.tile_number
                self.confidence_count = self.confidence_threshold  # сразу высокая уверенность
                self.initialized_from_gps = True
                
                #print(f" Found initial tile {self.current_tile} for GPS coordinates")
                #print(f"   Tile bounds: TL({top_lat}, {top_lon}) BR({bottom_lat}, {bottom_lon})")
                return True
        
        print(" No tile found for given GPS coordinates")
        return False
    
    def get_search_status(self):
        status = {
            'current_tile': self.current_tile,
            'confidence': self.confidence_count,
            'search_radius': self.search_radius,
            'consecutive_failures': self.consecutive_failures,
            'position_locked': self.confidence_count >= self.confidence_threshold,
            'max_radius': self.max_search_radius,
            'initialized_from_gps': self.initialized_from_gps  # новый статус
        }
        return status
    

    def parse_grid_size(self, filename):
        """Считывает размеры сетки из CSV файла"""
        try:
            with open(filename, 'r') as f:
                csv_reader = csv.reader(f, delimiter=',')
                line_count = 0

                for row in csv_reader:
                    if line_count == 0:
                        # Пропускаем заголовок
                        line_count += 1
                        continue

                    # Первая строка данных содержит размеры сетки
                    if len(row) >= 7:
                        try:
                            self.grid_width = int(row[5])  # grid_width
                            self.grid_height = int(row[6]) # grid_height
                            self.max_search_radius = max(self.grid_width, self.grid_height)
                            print(f" Grid size detected: {self.grid_width}x{self.grid_height}")
                            return True
                        except (ValueError, IndexError):
                            print(f" Error reading grid size from row: {row}")
                    break

            return False
        except Exception as e:
            print(f"Error reading grid size: {e}")
            return False

    def get_tile_number(self, filename):
        """Извлекает номер тайла из имени файла (например: sat_patch_0000.png → 0)"""
        import re, os

        basename = os.path.basename(filename)
        # Поддерживаем оба формата: sat_patch_XXXX и sat_map_XXXX
        match = re.search(r'(?:sat_patch|sat_map)_(\d+)', basename)
        if match:
            return int(match.group(1))  # 0-based индекс
        return None

    def coords_to_tile_number(self, x, y):
        """Конвертирует координаты (x,y) в номер тайла (0-based)"""
        if not self.grid_width:
            return None
        return y * self.grid_width + x

    def tile_number_to_coords(self, tile_number):
        """Конвертирует номер тайла в координаты (x,y)"""
        if not self.grid_width:
            return None
        y = tile_number // self.grid_width
        x = tile_number % self.grid_width
        return (x, y)

    def get_neighbor_tiles(self, center_tile_number, radius=None):
        """Возвращает номера соседних тайлов для любого тайла в сетке с заданным радиусом ВКЛЮЧАЯ центральный"""
        if not self.grid_width or not self.grid_height or center_tile_number is None:
            return None

        if radius is None:
            radius = self.search_radius

        center_x, center_y = self.tile_number_to_coords(center_tile_number)
        neighbors = set()

        # Проверяем всех соседей в заданном радиусе ВКЛЮЧАЯ центральный тайл
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                nx, ny = center_x + dx, center_y + dy
                # Проверяем границы сетки (0-based)
                if 0 <= nx < self.grid_width and 0 <= ny < self.grid_height:
                    neighbor_number = self.coords_to_tile_number(nx, ny)
                    neighbors.add(neighbor_number)

        return neighbors

    def expand_search_area(self):
        """Расширяет зону поиска при последовательных неудачах"""
        if self.max_search_radius is None:
            return
        if self.search_radius >= self.max_search_radius:
            self.search_radius = self.max_search_radius
            return

        self.search_radius = min(self.search_radius + 1, self.max_search_radius)
        self.consecutive_failures = 0  # сбрасываем счетчик неудач

    def reset_search_area(self):
        """Сбрасывает зону поиска до начального радиуса"""
        if self.search_radius > 1:
            self.search_radius = 1
        self.consecutive_failures = 0

    def is_good_match(self, matches_count):
        """Определяет является ли мэтчинг хорошим (10+ совпадений)"""
        return matches_count >= 10

    def update_position(self, tile_number, matches_count):
        """Обновляет текущую позицию дрона с адаптивным расширением зоны поиска"""
        is_good = (tile_number is not None) and self.is_good_match(matches_count)

        if is_good:
            if self.current_tile == tile_number:
                self.confidence_count += 1
            else:
                self.current_tile = tile_number
                self.confidence_count = 1

            self.reset_search_area()
            self.consecutive_failures = 0

            if self.confidence_count >= self.confidence_threshold:
                return True
        else:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.max_failures_before_expand:
                self.expand_search_area()

        return False

    def get_tiles_to_search(self):
        """Возвращает номера тайлов для поиска с учетом текущего радиуса"""
        if self.current_tile is not None and self.confidence_count >= self.confidence_threshold:
            neighbors = self.get_neighbor_tiles(self.current_tile, self.search_radius)
            return sorted(neighbors) if neighbors is not None else None
        else:
            if self.grid_width and self.grid_height:
                return list(range(self.grid_width * self.grid_height))
            return None