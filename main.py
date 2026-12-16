import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np


DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30
HEADER_HEIGHT = 125
MIN_THICKNESS = 2
MAX_THICKNESS = 80
TIP_IDS = [4, 8, 12, 16, 20]

HEADER_TOOLS = (
    (170, 295, 0, (0, 0, 255)),    # Red
    (436, 561, 1, (255, 0, 0)),    # Blue
    (700, 825, 2, (0, 255, 0)),    # Green
    (980, 1105, 3, (0, 0, 0)),     # Eraser
)


def clamp_thickness(radius: int) -> int:
    """Ensure brush thickness stays within valid OpenCV drawing bounds."""
    return max(MIN_THICKNESS, min(MAX_THICKNESS, int(radius)))


def load_headers(folder_path: str | Path = "Header") -> list[np.ndarray]:
    """Load and sort header toolbar images from disk."""
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Header folder not found: {folder}")

    image_paths = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    overlays = []
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is not None:
            overlays.append(img)

    if not overlays:
        raise ValueError(f"No valid header images found in: {folder}")
    return overlays


def detect_fingers(points: list[list[int]]) -> list[int]:
    """Return a 5-element list [thumb, index, middle, ring, pinky] of 1 (up) or 0 (down)."""
    if len(points) <= max(TIP_IDS):
        return [0, 0, 0, 0, 0]

    fingers = [1 if points[TIP_IDS[0]][0] < points[TIP_IDS[0] - 1][0] else 0]
    for idx in range(1, 5):
        fingers.append(1 if points[TIP_IDS[idx]][1] < points[TIP_IDS[idx] - 2][1] else 0)
    return fingers


def select_header_tool(
    x: int, y: int, overlays: list[np.ndarray]
) -> tuple[np.ndarray, tuple[int, int, int]] | None:
    """Return (header_image, bgr_color) if (x, y) hits a toolbar slot, else None."""
    if y >= HEADER_HEIGHT:
        return None
    for x_min, x_max, idx, color in HEADER_TOOLS:
        if x_min < x < x_max and idx < len(overlays):
            return overlays[idx], color
    return None


def open_camera(
    camera_index: int = 0,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
) -> cv2.VideoCapture:
    """Open webcam cross-platform and configure resolution/FPS."""
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}.")
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def main() -> None:
    import mediapipe as mp

    width, height = DEFAULT_WIDTH, DEFAULT_HEIGHT
    overlay_list = load_headers(Path(__file__).resolve().parent / "Header")
    header = overlay_list[0]
    draw_color = (0, 0, 255)
    thickness = 20

    img_canvas = np.zeros((height, width, 3), np.uint8)
    xp, yp = 0, 0

    cap = open_camera(width=width, height=height)
    mp_hands = mp.solutions.hands

    try:
        with mp_hands.Hands(
            min_detection_confidence=0.85,
            min_tracking_confidence=0.5,
            max_num_hands=1,
        ) as hands:
            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    print("Ignoring empty camera frame.")
                    break

                image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = hands.process(image)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        points = [
                            [int(lm.x * width), int(lm.y * height)]
                            for lm in hand_landmarks.landmark
                        ]
                        if not points:
                            continue

                        x1, y1 = points[8]   # Index finger
                        x2, y2 = points[12]  # Middle finger
                        x3, y3 = points[4]   # Thumb
                        x4, y4 = points[20]  # Pinky

                        fingers = detect_fingers(points)

                        # Selection mode: index + middle up
                        if fingers[1] and fingers[2] and all(fingers[i] == 0 for i in (0, 3, 4)):
                            xp, yp = x1, y1
                            selected = select_header_tool(x1, y1, overlay_list)
                            if selected is not None:
                                header, draw_color = selected
                            cv2.rectangle(
                                image, (x1 - 10, y1 - 15), (x2 + 10, y2 + 23), draw_color, cv2.FILLED
                            )

                        # Standby mode: index + pinky up
                        if fingers[1] and fingers[4] and all(fingers[i] == 0 for i in (0, 2, 3)):
                            cv2.line(image, (xp, yp), (x4, y4), draw_color, 5)
                            xp, yp = x1, y1

                        # Drawing mode: only index finger up
                        if fingers[1] and all(fingers[i] == 0 for i in (0, 2, 3, 4)):
                            cv2.circle(image, (x1, y1), max(1, thickness // 2), draw_color, cv2.FILLED)
                            if xp == 0 and yp == 0:
                                xp, yp = x1, y1
                            cv2.line(img_canvas, (xp, yp), (x1, y1), draw_color, thickness)
                            xp, yp = x1, y1

                        # Clear canvas: all fingers down
                        if all(f == 0 for f in fingers):
                            img_canvas = np.zeros((height, width, 3), np.uint8)
                            xp, yp = x1, y1

                        # Adjust brush thickness: thumb + index (+ optional pinky to confirm)
                        if fingers in ([1, 1, 0, 0, 0], [1, 1, 0, 0, 1]):
                            radius = int(math.hypot(x1 - x3, y1 - y3) / 3)
                            x0, y0 = (x1 + x3) / 2, (y1 + y3) / 2
                            v1, v2 = -(y1 - y3), x1 - x3
                            mod_v = math.hypot(v1, v2)
                            if mod_v != 0:
                                v1, v2 = v1 / mod_v, v2 / mod_v
                                offset = 3 + radius
                                cx, cy = int(x0 - v1 * offset), int(y0 - v2 * offset)
                                cv2.circle(image, (cx, cy), max(1, radius // 2), draw_color, -1)

                            if fingers[4]:
                                thickness = clamp_thickness(radius)
                                cv2.putText(
                                    image,
                                    f"Size: {thickness}",
                                    (x4 - 25, y4 - 8),
                                    cv2.FONT_HERSHEY_TRIPLEX,
                                    0.8,
                                    (0, 0, 0),
                                    1,
                                )
                                xp, yp = x1, y1

                image[0:HEADER_HEIGHT, 0:width] = header
                img_gray = cv2.cvtColor(img_canvas, cv2.COLOR_BGR2GRAY)
                _, img_inv = cv2.threshold(img_gray, 5, 255, cv2.THRESH_BINARY_INV)
                img_inv = cv2.cvtColor(img_inv, cv2.COLOR_GRAY2BGR)
                img = cv2.bitwise_and(image, img_inv)
                img = cv2.bitwise_or(img, img_canvas)

                cv2.imshow("MediaPipe Hands", img)
                if cv2.waitKey(3) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
