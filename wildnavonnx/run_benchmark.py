#!/usr/bin/env python3
"""CLI runner / benchmark for wildnavonnx (mirrors main.ipynb)."""
import argparse
import csv
import io
import math
import time
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np

from matching import clear_caches, match_image
from preprocessing import apply_advanced_correction
from utils import UniversalTileSystem


def haversine_meters(loc1, loc2):
    """Exact Haversine distance in meters (same Earth radius as haversine package: 6371.0088 km)."""
    lat1, lon1 = math.radians(loc1[0]), math.radians(loc1[1])
    lat2, lon2 = math.radians(loc2[0]), math.radians(loc2[1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    return 2.0 * 6371008.8 * math.asin(math.sqrt(a))


class GeoPhotoDrone:
    def __init__(self, filename, photo=0, latitude=0, longitude=0, altitude=0,
                 gimball_roll=0, gimball_yaw=0, gimball_pitch=0,
                 flight_roll=0, flight_yaw=0, flight_pitch=0):
        self.filename = filename
        self.photo = photo
        self.latitude = latitude
        self.longitude = longitude
        self.latitude_calculated = -1.0
        self.longitude_calculated = -1.0
        self.altitude = altitude
        self.gimball_roll = gimball_roll
        self.gimball_yaw = gimball_yaw
        self.gimball_pitch = gimball_pitch
        self.flight_roll = flight_roll
        self.flight_yaw = flight_yaw
        self.flight_pitch = flight_pitch
        self.corrected = False
        self.matched = False
        self.total_yaw = 0.0
        self.matched_tile = None


class GeoPhoto:
    def __init__(self, filename, photo, geo_top_left, geo_bottom_right):
        self.filename = filename
        self.photo = photo
        self.top_left_coord = geo_top_left
        self.bottom_right_coord = geo_bottom_right
        self.tile_number = None

    def __lt__(self, other):
        return self.filename < other.filename


def csv_read_drone_images(filename, query_dir):
    geo_list_drone = []
    with open(filename, encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        next(csv_reader)
        for row in csv_reader:
            geo_list_drone.append(
                GeoPhotoDrone(
                    query_dir / row[0],
                    0,
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                    float(row[6]),
                    float(row[7]),
                    float(row[8]),
                    float(row[9]),
                )
            )
    return geo_list_drone


def csv_read_sat_map(filename, map_dir, tile_system):
    geo_list = []
    tile_system.parse_grid_size(filename)
    with open(filename, encoding="utf-8") as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=",")
        next(csv_reader)
        for row in csv_reader:
            if len(row) < 5:
                continue
            image_path = map_dir / row[0]
            if not image_path.exists():
                continue
            geo_photo = GeoPhoto(
                image_path,
                None,
                (float(row[1]), float(row[2])),
                (float(row[3]), float(row[4])),
            )
            geo_photo.tile_number = tile_system.get_tile_number(row[0])
            geo_list.append(geo_photo)
    geo_list.sort()
    return geo_list


def calculate_geo_pose(geo_photo, center):
    latitude = geo_photo.top_left_coord[0] + center[1] * (
        geo_photo.bottom_right_coord[0] - geo_photo.top_left_coord[0]
    )
    longitude = geo_photo.top_left_coord[1] + center[0] * (
        geo_photo.bottom_right_coord[1] - geo_photo.top_left_coord[1]
    )
    return latitude, longitude


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Limit number of query images (0 = all)")
    parser.add_argument("--output", type=str, default="results/calculated_coordinates_fixed.csv")
    parser.add_argument("--save-artifacts", action="store_true")
    parser.add_argument("--save-debug-plots", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    clear_caches()
    map_path = Path("assets/map")
    query_path = Path("assets/query")
    output_csv = Path(args.output)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_query_path = output_csv.parent / "_tmp_query_image.png"

    tile_system = UniversalTileSystem()
    geo_images_list = csv_read_sat_map(map_path / "map.csv", map_path, tile_system)
    drone_images_list = csv_read_drone_images(query_path / "photo_metadata.csv", query_path)
    if args.limit > 0:
        drone_images_list = drone_images_list[: args.limit]

    init_lat = 43.5305947
    init_lon = 76.8176005
    tile_system.initialize_from_gps(init_lat, init_lon, geo_images_list)

    header = [
        "Filename", "Latitude", "Longitude", "Calculated_Latitude", "Calculated_Longitude",
        "Latitude_Error", "Longitude_Error", "Meters_Error", "Corrected", "Matched",
        "Total_Yaw", "Matched_Tile",
    ]

    t_all_start = time.time()
    frame_times = []
    errors = []

    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for i, drone_image in enumerate(drone_images_list):
            t0 = time.time()
            photo = cv2.imread(str(drone_image.filename))
            if photo is None:
                continue

            photo_corrected, total_yaw, _ = apply_advanced_correction(drone_image, photo)
            drone_image.corrected = True
            drone_image.total_yaw = total_yaw

            tiles_to_search = tile_system.get_tiles_to_search()
            cv2.imwrite(str(tmp_query_path), photo_corrected)

            if args.quiet:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    res = match_image(
                        tiles_to_search,
                        geo_images_list,
                        drone_photo_path=str(tmp_query_path),
                        query_index=i + 1,
                        save_artifacts=args.save_artifacts,
                        save_debug_plots=args.save_debug_plots,
                    )
            else:
                res = match_image(
                    tiles_to_search,
                    geo_images_list,
                    drone_photo_path=str(tmp_query_path),
                    query_index=i + 1,
                    save_artifacts=args.save_artifacts,
                    save_debug_plots=args.save_debug_plots,
                )

            (
                matched_geo_photo,
                center_new,
                _located_image_new,
                _features_mean_new,
                _query_image_new,
                feature_number,
                matched_tile_number,
            ) = res

            geom_ok = (
                center_new is not None
                and 0.0 <= center_new[0] <= 1.0
                and 0.0 <= center_new[1] <= 1.0
            )
            tile_system.update_position(
                matched_tile_number if geom_ok else None,
                feature_number if geom_ok else 0,
            )

            if (
                feature_number >= 10
                and matched_geo_photo is not None
                and geom_ok
            ):
                lat_c, lon_c = calculate_geo_pose(matched_geo_photo, center_new)
                drone_image.matched = True
                drone_image.latitude_calculated = lat_c
                drone_image.longitude_calculated = lon_c
                drone_image.matched_tile = matched_tile_number
                dist_error = haversine_meters(
                    (drone_image.latitude, drone_image.longitude),
                    (lat_c, lon_c),
                )
                lat_error = drone_image.latitude - lat_c
                lon_error = drone_image.longitude - lon_c
            else:
                dist_error = lat_error = lon_error = -1.0

            errors.append(dist_error)
            dt = time.time() - t0
            frame_times.append(dt)

            writer.writerow([
                drone_image.filename.name,
                drone_image.latitude,
                drone_image.longitude,
                drone_image.latitude_calculated,
                drone_image.longitude_calculated,
                lat_error,
                lon_error,
                dist_error,
                drone_image.corrected,
                drone_image.matched,
                drone_image.total_yaw,
                drone_image.matched_tile if drone_image.matched_tile is not None else -1,
            ])

            if (i + 1) % 100 == 0 or (i + 1) == len(drone_images_list):
                elapsed = time.time() - t_all_start
                valid_so_far = [e for e in errors if e >= 0]
                med = float(np.median(valid_so_far)) if valid_so_far else -1.0
                print(
                    f"[{i+1}/{len(drone_images_list)}] elapsed={elapsed:.1f}s "
                    f"matched={len(valid_so_far)}/{i+1} median={med:.2f}m avg_dt={np.mean(frame_times):.3f}s",
                    flush=True,
                )

    if tmp_query_path.exists():
        tmp_query_path.unlink()

    errs = np.array(errors, dtype=np.float64)
    valid = errs[errs >= 0]
    in60 = valid[valid < 60.0]
    total_sec = time.time() - t_all_start
    print("\n=== SUMMARY ===")
    print(f"Total={len(errs)} Matched={len(valid)} ({100.0*len(valid)/len(errs):.1f}%) Failed={(errs < 0).sum()} Outliers(>=60m)={(valid >= 60).sum()}")
    if len(valid) > 0:
        print(
            f"Valid: mean={valid.mean():.2f}m median={np.median(valid):.2f}m "
            f"p90={np.percentile(valid, 90):.2f}m p95={np.percentile(valid, 95):.2f}m "
            f"min={valid.min():.2f}m max={valid.max():.2f}m"
        )
    if len(in60) > 0:
        print(f"<60m:  count={len(in60)} mean={in60.mean():.2f}m median={np.median(in60):.2f}m")
    print(f"Total time: {total_sec:.1f}s ({len(errs)/total_sec:.2f} FPS, avg {np.mean(frame_times)*1000:.1f} ms/frame)")


if __name__ == "__main__":
    main()
