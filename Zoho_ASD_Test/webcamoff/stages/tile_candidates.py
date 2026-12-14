def intersection_ratio(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))

    intersection = ix * iy
    smaller = min(aw * ah, bw * bh)

    return intersection / smaller if smaller else 0


def detect_tile_candidates(cv2, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 110)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, kernel, iterations=2
    )
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    height, width = image.shape[:2]
    candidates = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        box_area = box_width * box_height
        area_ratio = box_area / float(width * height)
        aspect_ratio = box_width / float(box_height)

        if box_width < 120 or box_height < 75:
            continue
        if box_area < 15000 or area_ratio > 0.35:
            continue
        if not 0.55 <= aspect_ratio <= 3.2:
            continue
        candidates.append((x, y, box_width, box_height))

    candidates.sort(key=lambda box: box[2] * box[3], reverse=True)
    selected = []
    for candidate in candidates:
        if any(
            intersection_ratio(candidate, existing) > 0.65
            for existing in selected
        ):
            continue
        selected.append(candidate)

    return selected, edges, closed
