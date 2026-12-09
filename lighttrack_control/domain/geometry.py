import math


def roll_leveled_angles(cx, cy, fx, fy, camera_cx, camera_cy, roll):
    """Remove roll for an upright forward camera; return right/up angles.

    Rotate normalized rays, since fx and fy need not be equal. Camera image
    rotation is -roll, so leveling uses +roll in right/down image coordinates.
    """
    x = (cx - camera_cx) / fx
    y = (cy - camera_cy) / fy
    c, s = math.cos(roll), math.sin(roll)
    return math.atan2(c*x - s*y, 1.0), -math.atan2(s*x + c*y, 1.0)


def roll_unleveled_pixel_offset(yaw_angle, pitch_angle, fx, fy, roll):
    """Inverse of roll_leveled_angles for drawing in the original image."""
    x, y = math.tan(yaw_angle), -math.tan(pitch_angle)
    c, s = math.cos(roll), math.sin(roll)
    return (c*x + s*y) * fx, (-s*x + c*y) * fy


def adjust_bbox_to_16_9(bbox, canvas_width, canvas_height, target_width=1920, target_height=1080):
    """
    Adjust a single bounding box in pixel coordinates to fit a 16:9 aspect ratio and resize it to 1920x1080.
    Args:
        bbox (tuple): Bounding box in (x, y, w, h) format (top-left-x, top-left-y, width, height) in pixels.
        canvas_width (int): Current width of the canvas in pixels.
        canvas_height (int): Current height of the canvas in pixels.
        target_width (int): Target width of the resolution (default: 1920).
        target_height (int): Target height of the resolution (default: 1080).

    Returns:
        tuple: Adjusted bounding box in (x, y, w, h) format.
    """
    if canvas_width <= 0 or canvas_height <= 0:
        # Just return the original bbox (or optionally a default)
        return bbox
        
    # Step 1: Calculate the center of the bounding box relative to the canvas
    cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2  # Center of bbox (x + w/2, y + h/2)
    
    # Step 2: Adjust the canvas to 16:9 aspect ratio
    target_aspect_ratio = target_width / target_height

    # If the canvas is wider than 16:9, calculate black bars on the left and right
    if canvas_width / canvas_height > target_aspect_ratio:
        new_canvas_width = int(canvas_height * target_aspect_ratio)
        black_bar_width = (canvas_width - new_canvas_width) // 2
        # Crop the sides to fit a 16:9 aspect ratio
        cx -= black_bar_width
        canvas_width = new_canvas_width  # Simulate the 16:9 cropped canvas
    else:
        # No black bars (canvas is 16:9 or narrower)
        black_bar_width = 0

    # Step 3: Resize the coordinates based on the new 16:9 canvas to the target resolution
    scale_x = target_width / canvas_width
    scale_y = target_height / canvas_height

    # Adjust the coordinates based on the scaling factors
    cx_resized = cx * scale_x
    cy_resized = cy * scale_y
    w_resized = bbox[2] * scale_x
    h_resized = bbox[3] * scale_y

    # Return the new bounding box coordinates
    return int(cx_resized - w_resized / 2), int(cy_resized - h_resized / 2), int(w_resized), int(h_resized)
