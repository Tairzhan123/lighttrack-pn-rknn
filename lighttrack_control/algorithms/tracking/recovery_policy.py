"""Dependency-free peak separation, confirmation, and multiscale spiral recovery policies."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RecoverySearchTile:
    center_x: float
    center_y: float
    side: int
    tile_count: int


def compute_peak_separation(
    score_map,
    best_row,
    best_col,
    *,
    exclude_radius=2,
    exclude_radius_r=None,
    exclude_radius_c=None,
):
    """Compare the best score peak against the strongest remote peak outside the target footprint.

    Fixes the RV1106 sentinel bug where ``alternative_peak = -1.0`` artificially
    inflated ``peak_separation`` above 1.0 when no remote candidates existed.
    """
    rows = len(score_map)
    if rows == 0:
        return 0.0, 0.0, False
    cols = len(score_map[0])
    best_score = float(score_map[best_row][best_col])
    if not math.isfinite(best_score):
        return 0.0, 0.0, False

    rad_r = int(exclude_radius if exclude_radius_r is None else exclude_radius_r)
    rad_c = int(exclude_radius if exclude_radius_c is None else exclude_radius_c)
    if hasattr(score_map, "ndim") and hasattr(score_map, "shape") and score_map.ndim == 2:
        import numpy as np

        arr = np.asarray(score_map, dtype=np.float64)
        mask = np.isfinite(arr) & (arr >= 0.0)
        r0 = max(0, best_row - rad_r)
        r1 = min(rows, best_row + rad_r + 1)
        c0 = max(0, best_col - rad_c)
        c1 = min(cols, best_col + rad_c + 1)
        mask[r0:r1, c0:c1] = False
        if bool(mask.any()):
            alternative = float(arr[mask].max())
            found_alt = True
        else:
            alternative = 0.0
            found_alt = False
        return max(0.0, best_score - alternative), alternative, found_alt

    best_alt = 0.0
    found_alt = False
    for r in range(rows):
        if abs(r - best_row) <= rad_r:
            for c in range(cols):
                if abs(c - best_col) <= rad_c:
                    continue
                val = float(score_map[r][c])
                if math.isfinite(val) and val >= 0.0:
                    if not found_alt or val > best_alt:
                        best_alt = val
                        found_alt = True
        else:
            for c in range(cols):
                val = float(score_map[r][c])
                if math.isfinite(val) and val >= 0.0:
                    if not found_alt or val > best_alt:
                        best_alt = val
                        found_alt = True

    alternative = best_alt if found_alt else 0.0
    separation = max(0.0, best_score - alternative)
    return separation, alternative, found_alt


def scale_needs_confirmation(width, height, prior_width, prior_height, ratio_limit=1.20):
    """Return True when width or height jumped beyond ``ratio_limit``."""
    vals = (width, height, prior_width, prior_height, ratio_limit)
    if not all(math.isfinite(v) for v in vals) or min(width, height, prior_width, prior_height) <= 0.0:
        return True
    if ratio_limit <= 1.0:
        return True
    return (
        width / prior_width > ratio_limit
        or prior_width / width > ratio_limit
        or height / prior_height > ratio_limit
        or prior_height / height > ratio_limit
    )


def same_recovery_candidate(x, y, width, height, old_x, old_y, old_width, old_height):
    """Check temporal consistency of two candidate detections in both center and scale."""
    vals = (x, y, width, height, old_x, old_y, old_width, old_height)
    if not all(math.isfinite(v) for v in vals) or min(width, height, old_width, old_height) <= 0.0:
        return False
    dx = x - old_x
    dy = y - old_y
    old_diag = math.hypot(old_width, old_height)
    tolerance = max(48.0, old_diag * 0.75)
    wr = width / old_width
    hr = height / old_height
    return (
        dx * dx + dy * dy <= tolerance * tolerance
        and 0.65 <= wr <= 1.50
        and 0.65 <= hr <= 1.50
    )


def recovery_spiral_cell(columns, rows, origin_col, origin_row, sequence):
    """Return ``(col, row)`` in outward clockwise square-spiral order around ``origin``."""
    count = int(columns) * int(rows)
    if count <= 0:
        return 0, 0
    seq = int(sequence) % count
    oc = int(origin_col)
    orow = int(origin_row)
    if seq == 0:
        return oc, orow

    accepted = 0
    max_radius = max(int(columns), int(rows))
    for radius in range(1, max_radius + 1):
        for row in range(orow - radius + 1, orow + radius + 1):
            col = oc + radius
            if 0 <= col < columns and 0 <= row < rows:
                accepted += 1
                if accepted == seq:
                    return col, row
        for col in range(oc + radius - 1, oc - radius - 1, -1):
            row = orow + radius
            if 0 <= col < columns and 0 <= row < rows:
                accepted += 1
                if accepted == seq:
                    return col, row
        for row in range(orow + radius - 1, orow - radius - 1, -1):
            col = oc - radius
            if 0 <= col < columns and 0 <= row < rows:
                accepted += 1
                if accepted == seq:
                    return col, row
        for col in range(oc - radius + 1, oc + radius + 1):
            row = orow - radius
            if 0 <= col < columns and 0 <= row < rows:
                accepted += 1
                if accepted == seq:
                    return col, row
    return oc, orow


def scale_aware_recovery_tile(
    width,
    height,
    object_width,
    object_height,
    sequence,
    *,
    update_side=256,
    exemplar_side=128,
    origin_x=-1.0,
    origin_y=-1.0,
):
    """3-scale (1.0 / 1.6 / 0.7) outward spiral tile schedule, deduplicating identical crop sizes."""
    if width < 2 or height < 2:
        return RecoverySearchTile(0.0, 0.0, 0, 0)
    if not math.isfinite(object_width) or object_width < 2.0:
        object_width = 32.0
    if not math.isfinite(object_height) or object_height < 2.0:
        object_height = 32.0

    context = 0.5 * (object_width + object_height)
    template_side = math.sqrt((object_width + context) * (object_height + context))
    factors = (1.0, 1.6, 0.7)

    levels = []
    seen_sides = set()
    total = 0
    for factor in factors:
        requested = int(round(template_side * (float(update_side) / float(exemplar_side)) * factor))
        side = min(max(width, height), max(96, (requested + 1) & ~1))
        step = side * 0.72
        sx = max(0, width - side)
        sy = max(0, height - side)
        cols = 1 if sx == 0 else 1 + int(math.ceil(sx / step))
        rows = 1 if sy == 0 else 1 + int(math.ceil(sy / step))
        count = 0 if side in seen_sides else cols * rows
        seen_sides.add(side)
        levels.append((side, cols, rows, count))
        total += count

    tile = int(sequence) % max(1, total)
    ox = width * 0.5 if (not math.isfinite(origin_x) or origin_x < 0.0) else origin_x
    oy = height * 0.5 if (not math.isfinite(origin_y) or origin_y < 0.0) else origin_y

    for side, cols, rows, count in levels:
        if tile >= count:
            tile -= count
            continue
        origin_col = (
            0
            if cols == 1
            else int(round(max(0.0, min(1.0, (ox - side * 0.5) / max(1.0, width - side))) * (cols - 1)))
        )
        origin_row = (
            0
            if rows == 1
            else int(round(max(0.0, min(1.0, (oy - side * 0.5) / max(1.0, height - side))) * (rows - 1)))
        )
        col, row = recovery_spiral_cell(cols, rows, origin_col, origin_row, tile)
        x = width * 0.5 if cols == 1 else side * 0.5 + col * (width - side) / float(cols - 1)
        y = height * 0.5 if rows == 1 else side * 0.5 + row * (height - side) / float(rows - 1)
        return RecoverySearchTile(x, y, side, total)

    return RecoverySearchTile(width * 0.5, height * 0.5, levels[0][0], total)


def recovery_anchor_tile(
    width,
    height,
    object_width,
    object_height,
    *,
    update_side=256,
    exemplar_side=128,
    origin_x=0.0,
    origin_y=0.0,
):
    """Exact revisit of the last confirmed center at base scale."""
    base = scale_aware_recovery_tile(
        width,
        height,
        object_width,
        object_height,
        0,
        update_side=update_side,
        exemplar_side=exemplar_side,
        origin_x=origin_x,
        origin_y=origin_y,
    )
    if base.side == 0:
        return base
    return RecoverySearchTile(
        center_x=max(0.0, min(float(width - 1), float(origin_x))),
        center_y=max(0.0, min(float(height - 1), float(origin_y))),
        side=base.side,
        tile_count=base.tile_count,
    )


def local_recovery_tile(
    width,
    height,
    object_width,
    object_height,
    sequence,
    *,
    update_side=256,
    exemplar_side=128,
    anchor_x=0.0,
    anchor_y=0.0,
):
    """5x5 overlapping outward spiral around the last confirmed anchor."""
    base = recovery_anchor_tile(
        width,
        height,
        object_width,
        object_height,
        update_side=update_side,
        exemplar_side=exemplar_side,
        origin_x=anchor_x,
        origin_y=anchor_y,
    )
    if base.side <= 0:
        return base
    col, row = recovery_spiral_cell(5, 5, 2, 2, sequence)
    step = base.side * 0.75
    return RecoverySearchTile(
        center_x=max(0.0, min(float(width - 1), float(anchor_x) + (col - 2) * step)),
        center_y=max(0.0, min(float(height - 1), float(anchor_y) + (row - 2) * step)),
        side=base.side,
        tile_count=25,
    )


def recovery_anchor_revisit(attempt):
    """Every 5th global recovery attempt revisits the exact last confirmed center."""
    return int(attempt) % 5 == 0


def recovery_template_index(sequence, tiles_per_sweep, adapted_count):
    """Scan a complete sweep with immutable anchor (0) first, then optional adaptive memory."""
    if tiles_per_sweep <= 0:
        return 0
    return (int(sequence) // int(tiles_per_sweep)) % (int(adapted_count) + 1)
