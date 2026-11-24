from __future__ import annotations

import re
from typing import Any


_NAME_STOP_WORDS = {
    "about",
    "camera",
    "chat",
    "chrome",
    "close",
    "edit",
    "file",
    "help",
    "join",
    "meeting",
    "mute",
    "participants",
    "people",
    "share",
    "sheet",
    "unmute",
    "view",
}
_CONTROL_WORDS = {
    "camera",
    "chat",
    "leave",
    "microphone",
    "more",
    "mute",
    "participants",
    "record",
    "screen",
    "share",
    "settings",
    "unmute",
}


def _text_is_name_candidate(text: str) -> bool:
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if len(words) < 2 or len(words) > 5:
        return False
    if any(len(word) < 2 for word in words):
        return False
    if not all(word[0].isupper() for word in words):
        return False
    return not any(word.casefold() in _NAME_STOP_WORDS for word in words)


def _box_contains(outer: list[int], inner: list[int]) -> bool:
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    return (
        ix >= ox
        and iy >= oy
        and ix + iw <= ox + ow
        and iy + ih <= oy + oh
    )


def _expanded_tile(
    face: dict[str, Any],
    label: dict[str, Any],
    frame_width: int,
    frame_height: int,
) -> list[int]:
    fx, fy, fw, fh = (float(value) for value in face["bbox"])
    lx, ly, lw, lh = (float(value) for value in label["bbox"])
    padding_x = max(4.0, fw * 0.2)
    padding_y = max(4.0, fh * 0.12)
    left = max(0, int(min(fx, lx) - padding_x))
    top = max(0, int(min(fy, ly) - padding_y))
    right = min(frame_width, int(max(fx + fw, lx + lw) + padding_x))
    bottom = min(frame_height, int(max(fy + fh, ly + lh) + padding_y))
    return [left, top, max(1, right - left), max(1, bottom - top)]


def _label_face_matches(
    labels: list[dict[str, Any]],
    faces: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    matches: dict[int, dict[str, Any]] = {}
    for label_index, label in enumerate(labels):
        text = str(label.get("candidate_name") or "")
        if not _text_is_name_candidate(text):
            continue
        lx, ly, lw, lh = (float(value) for value in label["bbox"])
        candidates = []
        for face in faces:
            x, y, width, height = (float(value) for value in face["bbox"])
            horizontal_overlap = max(
                0.0,
                min(lx + lw, x + width) - max(lx, x),
            )
            overlap_ratio = horizontal_overlap / max(1.0, min(lw, width))
            center_distance = abs(lx + lw / 2 - (x + width / 2))
            label_below_face = (
                ly + lh >= y + height * 0.35
                and ly <= y + height * 1.8
            )
            horizontally_aligned = (
                overlap_ratio >= 0.2
                or center_distance <= max(width * 1.25, lw * 0.75)
            )
            if (
                horizontally_aligned
                and label_below_face
            ):
                candidates.append((center_distance, face))
        if len(candidates) == 1:
            matches[label_index] = candidates[0][1]
    return matches


def _edge_name_panel(
    labels: list[dict[str, Any]],
    frame_width: int,
    frame_height: int,
    face_match_indices: set[int],
) -> tuple[str, list[int], list[int]] | None:
    candidates = []
    for index, label in enumerate(labels):
        text = str(label.get("candidate_name") or "")
        if not _text_is_name_candidate(text):
            continue
        x, y, width, height = (int(value) for value in label["bbox"])
        if height < max(4, frame_height * 0.0075):
            continue
        center_x = x + width / 2
        if center_x <= frame_width * 0.28:
            side = "left"
        elif center_x >= frame_width * 0.72:
            side = "right"
        else:
            continue
        candidates.append((index, side, [x, y, width, height]))

    panel_candidates = []
    for side in ("left", "right"):
        side_items = [item for item in candidates if item[1] == side]
        if len(side_items) < 2:
            continue
        rows = sorted(
            side_items,
            key=lambda item: item[2][1] + item[2][3] / 2,
        )
        distinct_rows = []
        for item in rows:
            center_y = item[2][1] + item[2][3] / 2
            if distinct_rows:
                previous_y = (
                    distinct_rows[-1][2][1]
                    + distinct_rows[-1][2][3] / 2
                )
                if center_y - previous_y < max(12.0, frame_height * 0.015):
                    continue
            distinct_rows.append(item)
        has_face_label = any(
            item[0] in face_match_indices for item in distinct_rows
        )
        if len(distinct_rows) < 3 and not (
            len(distinct_rows) >= 2
            and has_face_label
        ):
            continue
        left = min(item[2][0] for item in distinct_rows)
        right = max(item[2][0] + item[2][2] for item in distinct_rows)
        top = min(item[2][1] for item in distinct_rows)
        bottom = max(item[2][1] + item[2][3] for item in distinct_rows)
        row_heights = sorted(item[2][3] for item in distinct_rows)
        median_text_height = row_heights[len(row_heights) // 2]
        x_centers = sorted(
            item[2][0] + item[2][2] / 2 for item in distinct_rows
        )
        column_counts = []
        current_column = []
        for center_x in x_centers:
            if (
                current_column
                and center_x - current_column[-1] > frame_width * 0.12
            ):
                column_counts.append(len(current_column))
                current_column = []
            current_column.append(center_x)
        if current_column:
            column_counts.append(len(current_column))
        if (
            right - left > frame_width * 0.5
            or bottom - top < frame_height * 0.08
            or median_text_height < frame_height * 0.008
            or max(column_counts) < len(distinct_rows) * 0.5
        ):
            continue
        if side == "right":
            panel_box = [
                max(0, int(left - frame_width * 0.03)),
                0,
                frame_width - max(0, int(left - frame_width * 0.03)),
                frame_height,
            ]
        else:
            panel_right = min(
                frame_width,
                int(right + frame_width * 0.03),
            )
            panel_box = [0, 0, panel_right, frame_height]
        label_indices = [item[0] for item in distinct_rows]
        panel_candidates.append((
            (
                int(has_face_label),
                len(distinct_rows),
                -round((right - left) / max(frame_width, 1), 3),
            ),
            side,
            panel_box,
            label_indices,
        ))
    if not panel_candidates:
        return None
    _, side, panel_box, label_indices = max(
        panel_candidates,
        key=lambda item: item[0],
    )
    return side, panel_box, label_indices


def _browser_chrome_region(
    frame: Any,
    labels: list[dict[str, Any]],
) -> list[int] | None:
    height, width = frame.shape[:2]
    top_labels = []
    for label in labels:
        x, y, box_width, box_height = (
            int(value) for value in label["bbox"]
        )
        if y + box_height <= height * 0.18 and box_height <= height * 0.035:
            top_labels.append((x, y, box_width, box_height))
    if len(top_labels) < 5:
        return None
    horizontal_span = (
        max(x + box_width for x, _, box_width, _ in top_labels)
        - min(x for x, _, _, _ in top_labels)
    )
    row_centers = sorted(
        y + box_height / 2 for _, y, _, box_height in top_labels
    )
    distinct_rows = []
    for center in row_centers:
        if not distinct_rows or center - distinct_rows[-1] > height * 0.012:
            distinct_rows.append(center)
    if horizontal_span < width * 0.3 or len(distinct_rows) < 2:
        return None
    boundary = min(
        height,
        max(y + box_height for _, y, _, box_height in top_labels)
        + max(2, int(height * 0.005)),
    )
    return [0, 0, width, boundary]


def _floating_controls_region(
    labels: list[dict[str, Any]],
    frame_width: int,
    frame_height: int,
) -> tuple[list[int], set[int]] | None:
    candidates = []
    for index, label in enumerate(labels):
        x, y, width, height = (int(value) for value in label["bbox"])
        if y + height / 2 < frame_height * 0.62:
            continue
        words = {
            word.casefold()
            for word in re.findall(
                r"[A-Za-z]+",
                str(label.get("candidate_name") or ""),
            )
        }
        if words.intersection(_CONTROL_WORDS):
            candidates.append((index, [x, y, width, height]))
    if len(candidates) < 3:
        return None
    left = min(box[0] for _, box in candidates)
    top = min(box[1] for _, box in candidates)
    right = max(box[0] + box[2] for _, box in candidates)
    bottom = max(box[1] + box[3] for _, box in candidates)
    if (
        right - left > frame_width * 0.55
        or bottom - top > frame_height * 0.3
    ):
        return None
    return (
        [left, top, right - left, bottom - top],
        {index for index, _ in candidates},
    )


class ZohoLayoutClassifier:
    """Conservatively classify visible Zoho UI regions using frame geometry."""

    def classify(
        self,
        frame: Any,
        labels: list[dict[str, Any]],
        tracked_faces: list[dict[str, Any]],
    ) -> dict[str, Any]:
        frame_height, frame_width = frame.shape[:2]
        face_matches = _label_face_matches(labels, tracked_faces)
        panel = _edge_name_panel(
            labels,
            frame_width,
            frame_height,
            set(face_matches),
        )
        browser_box = _browser_chrome_region(frame, labels)
        controls = _floating_controls_region(
            labels,
            frame_width,
            frame_height,
        )
        controls_box = controls[0] if controls else None
        control_indices = controls[1] if controls else set()
        face_label_indices = set(face_matches)

        panel_name_indices = set(panel[2]) if panel else set()
        if panel:
            panel_box = panel[1]
            panel_name_indices.update(
                index
                for index, label in enumerate(labels)
                if _text_is_name_candidate(
                    str(label.get("candidate_name") or "")
                )
                and _box_contains(
                    panel_box,
                    [int(value) for value in label["bbox"]],
                )
            )

        recognized_faces = []
        if panel:
            for index in face_label_indices:
                label_box = [
                    int(value) for value in labels[index]["bbox"]
                ]
                if _box_contains(panel[1], label_box):
                    recognized_faces.append(index)
        elif len(face_label_indices) >= 2:
            recognized_faces = sorted(face_label_indices)

        if panel and browser_box:
            layout_type = "browser_screen_share_with_participant_sidebar"
        elif panel:
            layout_type = "participant_sidebar"
        elif len(recognized_faces) >= 2:
            layout_type = "participant_video_grid"
        elif browser_box:
            layout_type = "browser_screen_share"
        else:
            layout_type = "unknown"

        participant_indices = set(panel_name_indices)
        if layout_type == "participant_video_grid":
            participant_indices.update(recognized_faces)
        if panel:
            participant_indices.update(recognized_faces)

        sidebar_boxes = []
        if panel:
            sidebar_boxes.append({
                "region_type": "participant_sidebar",
                "bbox": panel[1],
                "detection_reason": (
                    "Repeated name-like labels aligned in a frame-edge panel."
                ),
            })

        regions = list(sidebar_boxes)
        if browser_box:
            regions.append({
                "region_type": "browser_chrome",
                "bbox": browser_box,
                "detection_reason": (
                    "Multiple short OCR lines span the upper frame band."
                ),
            })
        if layout_type == "participant_video_grid":
            video_boxes = []
            for index in recognized_faces:
                face = face_matches[index]
                tile_box = _expanded_tile(
                    face,
                    labels[index],
                    frame_width,
                    frame_height,
                )
                regions.append({
                    "region_type": "participant_tile",
                    "bbox": tile_box,
                    "detection_reason": (
                        "A name label is geometrically aligned with a detected "
                        "face in a repeated video-tile layout."
                    ),
                })
                video_boxes.append(tile_box)
            if video_boxes:
                left = min(box[0] for box in video_boxes)
                top = min(box[1] for box in video_boxes)
                right = max(box[0] + box[2] for box in video_boxes)
                bottom = max(box[1] + box[3] for box in video_boxes)
                regions.append({
                    "region_type": "meeting_video",
                    "bbox": [left, top, right - left, bottom - top],
                    "detection_reason": (
                        "A repeated face/name video-tile arrangement was detected."
                    ),
                })
        if controls_box:
            regions.append({
                "region_type": "floating_controls",
                "bbox": controls_box,
                "detection_reason": (
                    "A compact lower-frame cluster of meeting control labels was detected."
                ),
            })
        if layout_type in {
            "browser_screen_share",
            "browser_screen_share_with_participant_sidebar",
        }:
            content_right = panel[1][0] if panel else frame_width
            content_top = browser_box[3] if browser_box else 0
            if content_right > 0 and frame_height > content_top:
                regions.append({
                    "region_type": "shared_screen",
                    "bbox": [
                        0,
                        content_top,
                        content_right,
                        frame_height - content_top,
                    ],
                    "detection_reason": (
                        "Browser-like frame header with a separate content area."
                    ),
                })

        participant_labels = []
        classified_labels = []
        panel_rows = sorted(
            (
                index
                for index in panel_name_indices
                if panel is not None
            ),
            key=lambda index: (
                labels[index]["bbox"][1] + labels[index]["bbox"][3] / 2
            ),
        )
        panel_row_positions = {
            index: position for position, index in enumerate(panel_rows)
        }

        for index, source_label in enumerate(labels):
            label = dict(source_label)
            text = str(source_label.get("candidate_name") or "").strip()
            label["ocr_text"] = text
            label["layout_type"] = layout_type
            label["region_type"] = "unknown"
            label["region_bbox"] = None
            label["participant_name_candidate"] = False
            label["participant_tile_id"] = None
            label["candidate_label_track_id"] = None
            label["tile_bbox"] = None
            face = face_matches.get(index)

            if (
                browser_box
                and _box_contains(
                    browser_box,
                    [int(value) for value in source_label["bbox"]],
                )
            ):
                label["region_type"] = "browser_chrome"
                label["region_bbox"] = browser_box
            elif panel and index in panel_name_indices:
                label["participant_name_candidate"] = True
                if face:
                    tile_box = _expanded_tile(
                        face,
                        source_label,
                        frame_width,
                        frame_height,
                    )
                    label["region_type"] = "participant_tile"
                    label["region_bbox"] = tile_box
                    label["tile_bbox"] = tile_box
                    label["track_id"] = face.get("track_id")
                    label["participant_tile_id"] = (
                        str(face.get("track_id"))
                        if face.get("track_id")
                        else None
                    )
                    label["candidate_label_track_id"] = (
                        label["participant_tile_id"]
                    )
                    label["association_status"] = "SPATIAL_CANDIDATE"
                else:
                    label["region_type"] = "participant_sidebar"
                    label["region_bbox"] = panel[1]
                    row_position = panel_row_positions[index]
                    center_y = (
                        source_label["bbox"][1]
                        + source_label["bbox"][3] / 2
                    )
                    previous_gap = frame_height
                    next_gap = frame_height
                    if row_position:
                        previous_index = panel_rows[row_position - 1]
                        previous_label = labels[previous_index]
                        previous_center = (
                            previous_label["bbox"][1]
                            + previous_label["bbox"][3] / 2
                        )
                        previous_gap = center_y - previous_center
                    if row_position + 1 < len(panel_rows):
                        next_index = panel_rows[row_position + 1]
                        next_label = labels[next_index]
                        next_center = (
                            next_label["bbox"][1]
                            + next_label["bbox"][3] / 2
                        )
                        next_gap = next_center - center_y
                    half_height = max(
                        source_label["bbox"][3] * 2,
                        min(previous_gap, next_gap) / 2,
                    )
                    top = max(0, int(center_y - half_height))
                    bottom = min(
                        frame_height,
                        int(center_y + half_height),
                    )
                    label["tile_bbox"] = [
                        panel[1][0],
                        top,
                        panel[1][2],
                        max(1, bottom - top),
                    ]
                    x_center = (
                        source_label["bbox"][0]
                        + source_label["bbox"][2] / 2
                    )
                    label["participant_tile_id"] = (
                        f"SIDEBAR_{round(x_center / frame_width * 1000):03d}_"
                        f"{round(center_y / frame_height * 1000):03d}"
                    )
                    label["candidate_label_track_id"] = (
                        label["participant_tile_id"]
                    )
                    label["association_status"] = "PARTICIPANT_UI_ROW"
                participant_labels.append(label)
            elif controls_box and index in control_indices:
                label["region_type"] = "floating_controls"
                label["region_bbox"] = controls_box
            elif layout_type == "participant_video_grid" and index in recognized_faces:
                tile_box = (
                    _expanded_tile(
                        face,
                        source_label,
                        frame_width,
                        frame_height,
                    )
                    if face
                    else None
                )
                label["region_type"] = "participant_tile"
                label["region_bbox"] = tile_box
                label["tile_bbox"] = tile_box
                label["participant_tile_id"] = (
                    str(face.get("track_id")) if face else None
                )
                label["candidate_label_track_id"] = (
                    label["participant_tile_id"]
                )
                label["track_id"] = face.get("track_id") if face else None
                label["association_status"] = (
                    "SPATIAL_CANDIDATE" if face else "UNASSOCIATED"
                )
                label["participant_name_candidate"] = bool(face)
                if face:
                    participant_labels.append(label)
            elif layout_type == "participant_video_grid" and index in participant_indices:
                label["region_type"] = "meeting_video"
            elif any(
                region["region_type"] == "shared_screen"
                and _box_contains(
                    region["bbox"],
                    [int(value) for value in source_label["bbox"]],
                )
                for region in regions
            ):
                label["region_type"] = "shared_screen"
                label["region_bbox"] = next(
                    region["bbox"]
                    for region in regions
                    if region["region_type"] == "shared_screen"
                    and _box_contains(
                        region["bbox"],
                        [int(value) for value in source_label["bbox"]],
                    )
                )

            label["candidate_name"] = (
                text if label["participant_name_candidate"] else None
            )
            classified_labels.append(label)

        return {
            "layout_type": layout_type,
            "layout_reason": (
                "A participant sidebar and/or browser-like region was detected."
                if layout_type != "unknown"
                else "No reliable participant or browser layout pattern was detected."
            ),
            "frame_width": frame_width,
            "frame_height": frame_height,
            "regions": regions,
            "labels": classified_labels,
            "participant_name_candidates": participant_labels,
            "participant_panel_detected": panel is not None,
            "browser_chrome_detected": browser_box is not None,
        }
