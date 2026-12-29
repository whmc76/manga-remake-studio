"""Low-level gutter, frame-line run-length, and 8-connected foreground-bridge detectors."""

from __future__ import annotations

from collections import deque


def find_gutters(mask: list[bool], min_len: int, start_limit: int, end_limit: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = max(0, start_limit)
    stop = min(n, end_limit)
    while i < stop:
        if mask[i]:
            j = i
            while j < stop and mask[j]:
                j += 1
            if (j - i) >= min_len:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def trim_box(
    gray_bytes: bytes,
    img_w: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    white_thresh: int = 242,
    min_ratio: float = 0.985,
) -> tuple[int, int, int, int] | None:
    rw = x2 - x1
    rh = y2 - y1
    if rw <= 2 or rh <= 2:
        return None
    while y1 < y2:
        row = gray_bytes[y1 * img_w + x1 : y1 * img_w + x2]
        if sum(1 for px in row if px >= white_thresh) >= rw * min_ratio:
            y1 += 1
        else:
            break
    while y2 > y1:
        row = gray_bytes[(y2 - 1) * img_w + x1 : (y2 - 1) * img_w + x2]
        if sum(1 for px in row if px >= white_thresh) >= rw * min_ratio:
            y2 -= 1
        else:
            break
    rh = y2 - y1
    if rh <= 2:
        return None
    while x1 < x2:
        if sum(1 for y in range(y1, y2) if gray_bytes[y * img_w + x1] >= white_thresh) >= rh * min_ratio:
            x1 += 1
        else:
            break
    while x2 > x1:
        if sum(1 for y in range(y1, y2) if gray_bytes[y * img_w + (x2 - 1)] >= white_thresh) >= rh * min_ratio:
            x2 -= 1
        else:
            break
    if (x2 - x1) <= 2 or (y2 - y1) <= 2:
        return None
    return (x1, y1, x2, y2)


def longest_dark_run_ratio(seq: bytes | list[int], dark_thresh: int = 85) -> float:
    """Return length of the longest contiguous dark ink run divided by span length."""
    best = cur = 0
    for v in seq:
        if v < dark_thresh:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best / max(1, len(seq))


def find_frame_dividers_horizontal(
    orig_bytes: bytes,
    img_w: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    dark_thresh: int = 85,
    min_run_ratio: float = 0.44,
    min_gap_px: int = 3,
    max_gap_px: int = 90,
) -> list[tuple[int, int, float]]:
    """Find crisp horizontal black frame-border divider bands ``(y_top_end, y_bot_start, score)``.

    Handles:
    - Two parallel black panel borders separated by a white/grey/dark gutter (even when hair/SFX
      crosses up to ~20% of the divider width).
    - Single strong black frame line (>= 0.62 contiguous run) dividing dark/bleed panels.
    """
    tw = x2 - x1
    th = y2 - y1
    if tw < 40 or th < 80:
        return []
    y_lo = y1 + max(18, int(th * 0.12))
    y_hi = y2 - max(18, int(th * 0.12))
    if y_hi <= y_lo:
        return []

    line_scores: list[tuple[int, float, float]] = []
    for y in range(y_lo, y_hi):
        row = orig_bytes[y * img_w + x1 : y * img_w + x2]
        lr = longest_dark_run_ratio(row, dark_thresh)
        dk = sum(1 for v in row if v < dark_thresh) / max(1, len(row))
        if lr >= min_run_ratio or (dk >= 0.88 and lr >= 0.45):
            line_scores.append((y, lr, dk))
    if not line_scores:
        return []

    # Merge contiguous thick border rows (1..5px) into frame-line clusters.
    clusters: list[tuple[int, int, float, float]] = []
    for y, lr, dk in line_scores:
        if not clusters or y - clusters[-1][1] > 5:
            clusters.append((y, y, lr, dk))
        else:
            ys, _ye, best_lr, best_dk = clusters[-1]
            clusters[-1] = (ys, y, max(best_lr, lr), max(best_dk, dk))

    img_h = len(orig_bytes) // img_w
    dividers: list[tuple[int, int, float]] = []
    used: set[int] = set()
    # Pair consecutive frame lines forming a gutter band [ye_top+1, ys_bot].
    # Require a GENUINE uniform gutter interior (>= 0.78 bright or dark) so internal objects
    # (like phone frames or train windows) are NEVER mistaken for panel dividers.
    for i in range(len(clusters) - 1):
        if i in used:
            continue
        _ys1, ye1, lr1, _dk1 = clusters[i]
        ys2, _ye2, lr2, _dk2 = clusters[i + 1]
        gap = ys2 - ye1 - 1
        if min_gap_px <= gap <= max_gap_px:
            gy1, gy2 = ye1 + 1, ys2
            bright_cnt = dark_cnt = tot_cnt = 0
            for yy in range(gy1, gy2):
                row = orig_bytes[yy * img_w + x1 : yy * img_w + x2]
                for v in row:
                    tot_cnt += 1
                    if v >= 225:
                        bright_cnt += 1
                    elif v < 60:
                        dark_cnt += 1
            uniform = max(bright_cnt, dark_cnt) / max(1, tot_cnt)
            if uniform >= 0.78 and (lr1 >= 0.48 and lr2 >= 0.48):
                used.add(i)
                used.add(i + 1)
                dividers.append((ye1 + 1, ys2, round((lr1 + lr2) * 0.5 + uniform * 0.3, 3)))
    # Accept a single dominant crisp border if backed by either:
    # (a) an adjacent bright/dark gutter row (>= 0.80) with lr >= 0.65, OR
    # (b) a thin crisp high-coverage drawn panel line (thickness <= 4, dk >= 0.88, lr >= 0.45)
    #     with a sharp drop-off (dark_frac <= 0.30) on an immediately adjacent band.
    for i, (ys, ye, lr, dk) in enumerate(clusters):
        if i in used:
            continue
        mid = (ys + ye) // 2
        if any(abs(mid - (d0 + d1) // 2) < 28 for d0, d1, _ in dividers):
            continue
        accepted = False
        if lr >= 0.65:
            for probe_y in (ys - 2, ys - 1, ye + 1, ye + 2):
                if 0 <= probe_y < img_h:
                    prow = orig_bytes[probe_y * img_w + x1 : probe_y * img_w + x2]
                    w_r = sum(1 for v in prow if v >= 228) / max(1, len(prow))
                    d_r = sum(1 for v in prow if v < 55) / max(1, len(prow))
                    if max(w_r, d_r) >= 0.80:
                        accepted = True
                        break
        if not accepted and (ye - ys) <= 4 and dk >= 0.88 and lr >= 0.45:
            for band in (range(max(0, ys - 3), ys), range(ye + 1, min(img_h, ye + 4))):
                b_list = list(band)
                if not b_list:
                    continue
                if all(
                    sum(1 for v in orig_bytes[by * img_w + x1 : by * img_w + x2] if v < dark_thresh)
                    / max(1, tw)
                    <= 0.30
                    for by in b_list
                ):
                    accepted = True
                    break
        if accepted:
            dividers.append((ys, ye + 1, round(max(lr, dk), 3)))

    dividers.sort(key=lambda d: d[0])
    return dividers


def find_frame_dividers_vertical(
    orig_bytes: bytes,
    img_w: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    *,
    dark_thresh: int = 85,
    min_run_ratio: float = 0.44,
    min_gap_px: int = 3,
    max_gap_px: int = 90,
) -> list[tuple[int, int, float]]:
    """Find crisp vertical black frame-border divider bands ``(x_left_end, x_right_start, score)``."""
    tw = x2 - x1
    th = y2 - y1
    if tw < 80 or th < 40:
        return []
    x_lo = x1 + max(18, int(tw * 0.12))
    x_hi = x2 - max(18, int(tw * 0.12))
    if x_hi <= x_lo:
        return []

    line_scores: list[tuple[int, float, float]] = []
    for x in range(x_lo, x_hi):
        col = [orig_bytes[y * img_w + x] for y in range(y1, y2)]
        lr = longest_dark_run_ratio(col, dark_thresh)
        dk = sum(1 for v in col if v < dark_thresh) / max(1, len(col))
        if lr >= min_run_ratio or (dk >= 0.88 and lr >= 0.45):
            line_scores.append((x, lr, dk))
    if not line_scores:
        return []

    clusters: list[tuple[int, int, float, float]] = []
    for x, lr, dk in line_scores:
        if not clusters or x - clusters[-1][1] > 5:
            clusters.append((x, x, lr, dk))
        else:
            xs, _xe, best_lr, best_dk = clusters[-1]
            clusters[-1] = (xs, x, max(best_lr, lr), max(best_dk, dk))

    dividers: list[tuple[int, int, float]] = []
    used: set[int] = set()
    for i in range(len(clusters) - 1):
        if i in used:
            continue
        _xs1, xe1, lr1, _dk1 = clusters[i]
        xs2, _xe2, lr2, _dk2 = clusters[i + 1]
        gap = xs2 - xe1 - 1
        if min_gap_px <= gap <= max_gap_px:
            bright_cnt = dark_cnt = tot_cnt = 0
            for xx in range(xe1 + 1, xs2):
                for yy in range(y1, y2):
                    v = orig_bytes[yy * img_w + xx]
                    tot_cnt += 1
                    if v >= 225:
                        bright_cnt += 1
                    elif v < 60:
                        dark_cnt += 1
            uniform = max(bright_cnt, dark_cnt) / max(1, tot_cnt)
            if uniform >= 0.78 and (lr1 >= 0.48 and lr2 >= 0.48):
                used.add(i)
                used.add(i + 1)
                dividers.append((xe1 + 1, xs2, round((lr1 + lr2) * 0.5 + uniform * 0.3, 3)))
    for i, (xs, xe, lr, dk) in enumerate(clusters):
        if i in used:
            continue
        mid = (xs + xe) // 2
        if any(abs(mid - (d0 + d1) // 2) < 28 for d0, d1, _ in dividers):
            continue
        accepted = False
        if lr >= 0.65:
            for probe_x in (xs - 2, xs - 1, xe + 1, xe + 2):
                if x1 <= probe_x < x2:
                    pcol = [orig_bytes[y * img_w + probe_x] for y in range(y1, y2)]
                    w_r = sum(1 for v in pcol if v >= 228) / max(1, len(pcol))
                    d_r = sum(1 for v in pcol if v < 55) / max(1, len(pcol))
                    if max(w_r, d_r) >= 0.80:
                        accepted = True
                        break
        if not accepted and (xe - xs) <= 4 and dk >= 0.88 and lr >= 0.45:
            for band in (range(max(x1, xs - 3), xs), range(xe + 1, min(x2, xe + 4))):
                b_list = list(band)
                if not b_list:
                    continue
                if all(
                    sum(1 for y in range(y1, y2) if orig_bytes[y * img_w + bx] < dark_thresh)
                    / max(1, th)
                    <= 0.30
                    for bx in b_list
                ):
                    accepted = True
                    break
        if accepted:
            dividers.append((xs, xe + 1, round(max(lr, dk), 3)))

    dividers.sort(key=lambda d: d[0])
    return dividers


def has_foreground_bridge_horizontal(
    orig_bytes: bytes,
    overlay_mask: bytearray,
    img_w: int,
    img_h: int,
    x1: int,
    x2: int,
    y_start: int,
    y_end: int,
    dark_thresh: int = 215,
) -> bool:
    """Return True if ANY non-overlay dark/antialiased pixel bridges across horizontal gutter [y_start, y_end]."""
    band_top = max(0, y_start - 1)
    band_bot = min(img_h - 1, y_end)
    if band_bot <= band_top:
        return False
    any_dark = False
    for y in range(y_start, min(img_h, y_end)):
        row = y * img_w
        for x in range(x1, x2):
            idx = row + x
            if not overlay_mask[idx] and orig_bytes[idx] < dark_thresh:
                any_dark = True
                break
        if any_dark:
            break
    if not any_dark:
        return False

    seeds: list[tuple[int, int]] = []
    for x in range(x1, x2):
        idx = band_top * img_w + x
        if not overlay_mask[idx] and orig_bytes[idx] < dark_thresh:
            seeds.append((x, band_top))
    if not seeds:
        return False

    band_h = band_bot - band_top + 1
    span_w = x2 - x1
    visited = bytearray(span_w * band_h)
    q: deque[tuple[int, int]] = deque()
    for sx, sy in seeds:
        vi = (sy - band_top) * span_w + (sx - x1)
        visited[vi] = 1
        q.append((sx, sy))

    while q:
        cx, cy = q.popleft()
        if cy >= band_bot:
            return True
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < band_top or ny > band_bot:
                continue
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = cx + dx
                if nx < x1 or nx >= x2:
                    continue
                vi = (ny - band_top) * span_w + (nx - x1)
                if visited[vi]:
                    continue
                oi = ny * img_w + nx
                if not overlay_mask[oi] and orig_bytes[oi] < dark_thresh:
                    visited[vi] = 1
                    q.append((nx, ny))
    return False


def has_foreground_bridge_vertical(
    orig_bytes: bytes,
    overlay_mask: bytearray,
    img_w: int,
    img_h: int,
    y1: int,
    y2: int,
    x_start: int,
    x_end: int,
    dark_thresh: int = 215,
) -> bool:
    """Return True if ANY non-overlay dark/antialiased pixel bridges across vertical gutter [x_start, x_end]."""
    band_left = max(0, x_start - 1)
    band_right = min(img_w - 1, x_end)
    if band_right <= band_left:
        return False

    any_dark = False
    for y in range(y1, y2):
        row = y * img_w
        for x in range(x_start, min(img_w, x_end)):
            idx = row + x
            if not overlay_mask[idx] and orig_bytes[idx] < dark_thresh:
                any_dark = True
                break
        if any_dark:
            break
    if not any_dark:
        return False

    seeds: list[tuple[int, int]] = []
    for y in range(y1, y2):
        idx = y * img_w + band_left
        if not overlay_mask[idx] and orig_bytes[idx] < dark_thresh:
            seeds.append((band_left, y))
    if not seeds:
        return False

    band_w = band_right - band_left + 1
    span_h = y2 - y1
    visited = bytearray(band_w * span_h)
    q: deque[tuple[int, int]] = deque()
    for sx, sy in seeds:
        vi = (sy - y1) * band_w + (sx - band_left)
        visited[vi] = 1
        q.append((sx, sy))

    while q:
        cx, cy = q.popleft()
        if cx >= band_right:
            return True
        for dy in (-1, 0, 1):
            ny = cy + dy
            if ny < y1 or ny >= y2:
                continue
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx = cx + dx
                if nx < band_left or nx > band_right:
                    continue
                vi = (ny - y1) * band_w + (nx - band_left)
                if visited[vi]:
                    continue
                oi = ny * img_w + nx
                if not overlay_mask[oi] and orig_bytes[oi] < dark_thresh:
                    visited[vi] = 1
                    q.append((nx, ny))
    return False
