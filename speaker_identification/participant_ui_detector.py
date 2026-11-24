from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path
from typing import Any


class ParticipantUIDetector:
    """Read meeting participant labels and supported active-speaker markers."""

    _ICON_THRESHOLD = 0.85
    _ICON_SCALES = (0.65, 0.7, 0.75, 0.85, 1.0, 1.15)

    def __init__(self) -> None:
        import cv2

        asset_dir = Path(__file__).resolve().parent / "assets"
        self._cv2 = cv2
        self._muted_mic = self._load_template(
            asset_dir / "zoho_muted_mic_template.png"
        )
        self._camera_off = self._load_template(
            asset_dir / "zoho_camera_off_template.png"
        )
        self._next_evidence_number = 1

    def _load_template(self, path: Path) -> Any:
        template = self._cv2.imread(str(path), self._cv2.IMREAD_GRAYSCALE)
        if template is None:
            raise FileNotFoundError(f"Zoho UI icon template is missing: {path}")
        return template

    def _icon_match(
        self,
        gray: Any,
        label: dict[str, Any],
        template: Any,
    ) -> tuple[float, tuple[int, int]]:
        x, y, width, height = (int(value) for value in label["bbox"])
        frame_height, frame_width = gray.shape[:2]
        left = max(0, x + width - 35)
        top = max(0, y - 9)
        right = min(frame_width, x + width + 85)
        bottom = min(frame_height, y + height + 12)
        region = gray[top:bottom, left:right]
        if (
            region.shape[0] < 6
            or region.shape[1] < 6
        ):
            return 0.0, (0, 0)

        best_score = 0.0
        best_location = (0, 0)
        seen_sizes = set()
        for scale in self._ICON_SCALES:
            width = max(6, round(template.shape[1] * scale))
            height = max(6, round(template.shape[0] * scale))
            if (width, height) in seen_sizes:
                continue
            seen_sizes.add((width, height))
            if height > region.shape[0] or width > region.shape[1]:
                continue
            interpolation = (
                self._cv2.INTER_AREA
                if scale < 1.0
                else self._cv2.INTER_CUBIC
            )
            resized = self._cv2.resize(
                template,
                (width, height),
                interpolation=interpolation,
            )
            _, score, _, location = self._cv2.minMaxLoc(
                self._cv2.matchTemplate(
                    region,
                    resized,
                    self._cv2.TM_CCOEFF_NORMED,
                )
            )
            if score > best_score:
                best_score = float(score)
                best_location = (left + location[0], top + location[1])
        return best_score, best_location

    def _green_bar_indicator(
        self,
        hsv: Any,
        label: dict[str, Any],
    ) -> list[int] | None:
        x, y, _, height = (int(value) for value in label["bbox"])
        frame_height, frame_width = hsv.shape[:2]
        left = max(0, x - 40)
        top = max(0, y - 8)
        right = min(frame_width, x)
        bottom = min(frame_height, y + height + 8)
        region = hsv[top:bottom, left:right]
        if region.size == 0:
            return None

        green = self._cv2.inRange(region, (35, 70, 70), (95, 255, 255))
        count, _, stats, _ = self._cv2.connectedComponentsWithStats(
            green,
            connectivity=8,
        )
        bars = []
        for index in range(1, count):
            bar_x, bar_y, width, bar_height, area = (
                int(value) for value in stats[index]
            )
            if (
                2 <= width <= 5
                and 5 <= bar_height <= 16
                and 5 <= area <= 50
            ):
                bars.append({
                    "bbox": [
                        left + bar_x,
                        top + bar_y,
                        width,
                        bar_height,
                    ],
                    "center_x": left + float(bar_x) + width / 2,
                    "bottom": top + bar_y + bar_height,
                })

        # Zoho's active-speaker marker is three green audio bars beside the name.
        for group in combinations(bars, 3):
            ordered = sorted(group, key=lambda item: item["center_x"])
            centers = [item["center_x"] for item in ordered]
            heights = [item["bbox"][3] for item in ordered]
            bottoms = [item["bottom"] for item in ordered]
            gaps = [
                centers[index + 1] - centers[index]
                for index in range(len(centers) - 1)
            ]
            if (
                centers[-1] - centers[0] <= 16
                and all(3 <= gap <= 7 for gap in gaps)
                and max(bottoms) - min(bottoms) <= 3
                and max(heights) - min(heights) >= 2
            ):
                x1 = min(item["bbox"][0] for item in ordered)
                y1 = min(item["bbox"][1] for item in ordered)
                x2 = max(
                    item["bbox"][0] + item["bbox"][2]
                    for item in ordered
                )
                y2 = max(
                    item["bbox"][1] + item["bbox"][3]
                    for item in ordered
                )
                return [x1, y1, x2 - x1, y2 - y1]
        return None

    @staticmethod
    def _inside_tile(indicator_bbox: list[int], tile_bbox: list[int]) -> bool:
        x, y, width, height = indicator_bbox
        tile_x, tile_y, tile_width, tile_height = tile_bbox
        return (
            x >= tile_x
            and y >= tile_y
            and x + width <= tile_x + tile_width
            and y + height <= tile_y + tile_height
        )

    def _active_speaker_indicator(
        self,
        hsv: Any,
        label: dict[str, Any],
    ) -> list[int] | None:
        tile_bbox = label.get("tile_bbox")
        if not isinstance(tile_bbox, list) or len(tile_bbox) != 4:
            return None
        candidate = self._green_bar_indicator(hsv, label)
        if candidate is None or not self._inside_tile(candidate, tile_bbox):
            return None
        return candidate

    def _zoom_gallery_borders(self, hsv: Any) -> list[list[int]]:
        cv2 = self._cv2
        import numpy as np

        green = cv2.inRange(hsv, (35, 70, 70), (95, 255, 255))
        green = cv2.morphologyEx(
            green,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), dtype=np.uint8),
        )
        component_count, component_labels, stats, _ = (
            cv2.connectedComponentsWithStats(green, connectivity=8)
        )
        frame_height, frame_width = green.shape[:2]
        minimum_width = max(90, int(frame_width * 0.075))
        minimum_height = max(50, int(frame_height * 0.065))
        frame_area = frame_width * frame_height
        borders = []

        for component_id in range(1, component_count):
            x, y, width, height, area = (
                int(value) for value in stats[component_id]
            )
            if (
                width < minimum_width
                or height < minimum_height
                or width * height > frame_area * 0.35
                or not 0.85 <= width / max(height, 1) <= 3.5
            ):
                continue

            density = area / max(width * height, 1)
            if not 0.01 <= density <= 0.2:
                continue

            component = (
                component_labels[y:y + height, x:x + width] == component_id
            )
            edge_width = max(3, min(8, min(width, height) // 20))
            edge_coverage = (
                float(np.count_nonzero(np.any(
                    component[:edge_width, :],
                    axis=0,
                ))) / width,
                float(np.count_nonzero(np.any(
                    component[-edge_width:, :],
                    axis=0,
                ))) / width,
                float(np.count_nonzero(np.any(
                    component[:, :edge_width],
                    axis=1,
                ))) / height,
                float(np.count_nonzero(np.any(
                    component[:, -edge_width:],
                    axis=1,
                ))) / height,
            )
            if min(edge_coverage) < 0.55:
                continue
            borders.append([x, y, width, height])

        return borders

    def _zoom_border_for_label(
        self,
        label: dict[str, Any],
        borders: list[list[int]],
    ) -> list[int] | None:
        label_bbox = label.get("bbox")
        if not isinstance(label_bbox, list) or len(label_bbox) != 4:
            return None
        x, y, width, height = (float(value) for value in label_bbox)
        center_x = x + width / 2
        center_y = y + height / 2
        matches = [
            border
            for border in borders
            if (
                border[0] <= center_x <= border[0] + border[2] * 0.72
                and border[1] + border[3] * 0.6 <= center_y
                <= border[1] + border[3]
            )
        ]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _zoom_gallery_name(label: dict[str, Any]) -> str | None:
        raw_name = str(
            label.get("candidate_name") or label.get("ocr_text") or ""
        )
        name = " ".join(
            re.sub(r"[^A-Za-z0-9'’ -]+", " ", raw_name).split()
        ).strip(" -")
        words = name.split()
        if (
            len(words) > 1
            and words[0].casefold().rstrip(".")
            in {"cr", "councillor", "councilor", "mayor"}
        ):
            name = " ".join(words[1:])
        words = re.findall(r"[A-Za-z][A-Za-z'-]*", name)
        if (
            not words
            or len(words) > 5
            or sum(len(word) for word in words) < 4
            or name.casefold() in {
                "zoom",
                "mute",
                "unmute",
                "share",
                "participants",
                "camera",
            }
        ):
            return None
        return name

    def _visual_tiles(self, frame: Any) -> list[dict[str, Any]]:
        cv2 = self._cv2
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        foreground = cv2.threshold(gray, 18, 255, cv2.THRESH_BINARY)[1]
        foreground = cv2.morphologyEx(
            foreground,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            foreground,
            connectivity=8,
        )
        frame_area = frame.shape[0] * frame.shape[1]
        minimum_area = max(12_000, int(frame_area * 0.005))
        tiles = []
        for index in range(1, count):
            x, y, width, height, area = (
                int(value) for value in stats[index]
            )
            if (
                area < minimum_area
                or width < 80
                or height < 80
                or width / max(height, 1) > 3.0
                or height / max(width, 1) > 3.0
            ):
                continue
            tiles.append({
                "bbox": [x, y, width, height],
                "area": area,
                "area_ratio": area / frame_area,
            })
        return tiles

    @staticmethod
    def _associate_label_to_tile(
        label: dict[str, Any],
        tiles: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        x, y, width, height = (float(value) for value in label["bbox"])
        label_center_y = y + height / 2
        matches = []
        for tile in tiles:
            tile_x, tile_y, tile_width, tile_height = tile["bbox"]
            tile_right = tile_x + tile_width
            tile_bottom = tile_y + tile_height
            horizontal_gap = max(tile_x - (x + width), 0.0, x - tile_right)
            vertical_gap = abs(tile_bottom - label_center_y)
            if (
                horizontal_gap > max(160.0, tile_width * 0.22)
                or vertical_gap > max(60.0, tile_height * 0.12)
            ):
                continue
            score = (
                horizontal_gap / max(tile_width, 1)
                + vertical_gap / max(tile_height, 1)
            )
            matches.append((score, tile))
        matches.sort(key=lambda item: item[0])
        if not matches:
            return None
        if len(matches) > 1 and matches[1][0] - matches[0][0] < 0.12:
            return None
        return matches[0][1]

    def detect_zoom_borders(self, frame: Any) -> list[list[int]]:
        cv2 = self._cv2
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return self._zoom_gallery_borders(hsv)

    def observe(
        self,
        frame: Any,
        timestamp: float,
        labels: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        cv2 = self._cv2
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        zoom_borders = self._zoom_gallery_borders(hsv)
        tile_observations = []
        rejected_indicators = []

        for label in labels:
            zoom_border_bbox = self._zoom_border_for_label(
                label,
                zoom_borders,
            )
            zoom_name = (
                self._zoom_gallery_name(label)
                if zoom_border_bbox is not None
                else None
            )
            is_zoom_gallery_label = bool(zoom_border_bbox and zoom_name)
            name = " ".join(
                str(label.get("candidate_name") or "").split()
            )
            if is_zoom_gallery_label:
                name = str(zoom_name)
            region_type = str(label.get("region_type") or "unknown")
            tile_bbox = label.get("tile_bbox")
            participant_tile_id = str(
                label.get("participant_tile_id") or ""
            ).strip()
            if is_zoom_gallery_label:
                tile_bbox = zoom_border_bbox
                participant_tile_id = participant_tile_id or (
                    "ZOOM_TILE_"
                    + "_".join(str(value) for value in zoom_border_bbox)
                )
            if (
                not name
                or (
                    not is_zoom_gallery_label
                    and label.get("participant_name_candidate") is not True
                )
                or (
                    not is_zoom_gallery_label
                    and region_type not in {
                        "participant_tile",
                        "participant_sidebar",
                    }
                )
                or not isinstance(tile_bbox, list)
                or len(tile_bbox) != 4
                or not participant_tile_id
            ):
                if region_type != "unknown" and str(
                    label.get("ocr_text") or label.get("candidate_name") or ""
                ).strip():
                    indicator = self._green_bar_indicator(hsv, label)
                    if indicator is not None:
                        rejected_indicators.append({
                            "timestamp": round(float(timestamp), 3),
                            "indicator_bbox": indicator,
                            "label_bbox": list(label.get("bbox", [])),
                            "region_type": region_type,
                            "participant_tile_id": None,
                            "detection_reason": (
                                "Indicator-like pixels were outside a recognized "
                                "participant tile."
                            ),
                        })
                continue

            words = name.split()
            confidence = float(label.get("ocr_confidence") or 0.0)
            if (
                not name
                or not any(character.isalpha() for character in name)
                or len(words) > 5
                or confidence < 60.0
            ):
                continue

            muted_score, muted_location = self._icon_match(
                gray,
                label,
                self._muted_mic,
            )
            camera_score, camera_location = self._icon_match(
                gray,
                label,
                self._camera_off,
            )
            microphone_state = (
                "MUTED"
                if muted_score >= self._ICON_THRESHOLD
                else "UNKNOWN"
            )
            camera_state = (
                "CAMERA_OFF"
                if camera_score >= self._ICON_THRESHOLD
                else "UNKNOWN"
            )
            if muted_score >= self._ICON_THRESHOLD and camera_score < self._ICON_THRESHOLD:
                camera_state = "CAMERA_ON_OR_ICON_UNAVAILABLE"

            raw_indicator_bbox = self._green_bar_indicator(hsv, label)
            zoho_indicator_bbox = (
                raw_indicator_bbox
                if (
                    not is_zoom_gallery_label
                    and raw_indicator_bbox
                    and self._inside_tile(raw_indicator_bbox, tile_bbox)
                )
                else None
            )
            if zoho_indicator_bbox is not None:
                active_indicator_bbox = zoho_indicator_bbox
                indicator_type = "ZOHO_GREEN_BARS"
            elif is_zoom_gallery_label:
                active_indicator_bbox = zoom_border_bbox
                indicator_type = "ZOOM_GALLERY_BORDER"
            else:
                active_indicator_bbox = None
                indicator_type = None

            if raw_indicator_bbox and zoho_indicator_bbox is None:
                rejected_indicators.append({
                    "timestamp": round(float(timestamp), 3),
                    "indicator_bbox": raw_indicator_bbox,
                    "label_bbox": list(label["bbox"]),
                    "region_type": region_type,
                    "participant_tile_id": (
                        participant_tile_id or None
                    ),
                    "detection_reason": (
                        "Indicator-like pixels fell outside the associated "
                        "participant tile bounding box."
                    ),
                })
            evidence_id = f"UI_{self._next_evidence_number:06d}"
            self._next_evidence_number += 1
            evidence_source = ["meeting_video_display_name"]
            if muted_score >= self._ICON_THRESHOLD:
                evidence_source.append("meeting_microphone_icon")
            if camera_score >= self._ICON_THRESHOLD:
                evidence_source.append("meeting_camera_icon")
            if indicator_type == "ZOHO_GREEN_BARS":
                evidence_source.append("zoho_active_speaker_indicator")
            elif indicator_type == "ZOOM_GALLERY_BORDER":
                evidence_source.append("zoom_gallery_active_speaker_border")

            tile_observations.append({
                "evidence_id": evidence_id,
                "timestamp": round(float(timestamp), 3),
                "participant_name": name,
                "ocr_confidence": round(confidence, 2),
                "label_bbox": list(label["bbox"]),
                "region_type": (
                    "participant_tile" if is_zoom_gallery_label else region_type
                ),
                "participant_tile_id": participant_tile_id,
                "candidate_label_track_id": label.get(
                    "candidate_label_track_id"
                ),
                "microphone_state": microphone_state,
                "camera_state": camera_state,
                "muted_mic_template_score": round(muted_score, 4),
                "camera_off_template_score": round(camera_score, 4),
                "active_speaker_indicator_bbox": active_indicator_bbox,
                "active_speaker_indicator_type": indicator_type,
                "active_speaker_indicator_verified": (
                    active_indicator_bbox is not None
                ),
                "active_speaker_detection_reason": (
                    (
                        "A Zoom gallery border enclosed this participant name."
                        if indicator_type == "ZOOM_GALLERY_BORDER"
                        else "Zoho green-bar indicator was contained by a recognized participant tile."
                    )
                    if indicator_type
                    else None
                ),
                "mic_icon_bbox": (
                    [
                        muted_location[0],
                        muted_location[1],
                        int(self._muted_mic.shape[1]),
                        int(self._muted_mic.shape[0]),
                    ]
                    if muted_score >= self._ICON_THRESHOLD
                    else None
                ),
                "camera_icon_bbox": (
                    [
                        camera_location[0],
                        camera_location[1],
                        int(self._camera_off.shape[1]),
                        int(self._camera_off.shape[0]),
                    ]
                    if camera_score >= self._ICON_THRESHOLD
                    else None
                ),
                "tile_bbox": list(tile_bbox),
                "evidence_source": evidence_source,
            })

        active = {
            "timestamp": round(float(timestamp), 3),
            "participant_name": None,
            "participant_tile_id": None,
            "status": "UNKNOWN",
            "evidence_ids": [],
            "evidence_source": [],
            "reason": "No supported active-speaker indicator was detected.",
            "active_speaker_indicator_ambiguous": False,
            "unique_unmuted_mic_candidate": False,
            "rejected_active_indicator_candidates": rejected_indicators,
        }
        selected = None
        active_indicators = [
            item
            for item in tile_observations
            if item["active_speaker_indicator_verified"]
        ]
        if len(active_indicators) == 1:
            selected = active_indicators[0]
        elif len(active_indicators) > 1:
            active["status"] = "AMBIGUOUS"
            active["active_speaker_indicator_ambiguous"] = True
            active["evidence_ids"] = [
                item["evidence_id"] for item in active_indicators
            ]
            active["participant_tile_ids"] = [
                item.get("participant_tile_id")
                for item in active_indicators
            ]
            active["reason"] = (
                "Multiple active-speaker indicators were present."
            )
            return tile_observations, active
        if selected:
            active = {
                "timestamp": round(float(timestamp), 3),
                "participant_name": selected["participant_name"],
                "participant_tile_id": selected.get("participant_tile_id"),
                "status": "CANDIDATE",
                "evidence_ids": [selected["evidence_id"]],
                "evidence_source": list(dict.fromkeys([
                    *selected["evidence_source"],
                    "pyannote_timestamp_overlap",
                ])),
                "microphone_state": selected["microphone_state"],
                "unique_unmuted_mic_candidate": False,
                "mic_exclusivity_verified": False,
                "camera_state": selected["camera_state"],
                "active_speaker_indicator_verified": (
                    selected["active_speaker_indicator_verified"]
                ),
                "active_speaker_indicator_bbox": (
                    selected["active_speaker_indicator_bbox"]
                ),
                "active_speaker_indicator_type": (
                    selected["active_speaker_indicator_type"]
                ),
                "detection_reason": (
                    selected["active_speaker_detection_reason"]
                ),
                "tile_bbox": selected["tile_bbox"],
                "reason": (
                    (
                        "A Zoom gallery border enclosed this participant's name."
                        if selected["active_speaker_indicator_type"]
                        == "ZOOM_GALLERY_BORDER"
                        else "Zoho's active-speaker indicator was adjacent to this "
                        "participant's name inside a recognized participant tile."
                    )
                ),
                "rejected_active_indicator_candidates": rejected_indicators,
            }

        return tile_observations, active
