#!/usr/bin/env python3
"""Webcam virtual steering wheel for laptop racing games.

Controls are generated from the angle between two detected hands:
- hands level: straight
- right hand higher: steer left
- left hand higher: steer right

The program starts DISARMED. Press F8 to enable/disable keyboard output.
Press F7 to calibrate the current hand position as straight, and F9 to quit.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput import keyboard


# ---------------------------------------------------------------------------
# User configuration
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
MIRROR_CAMERA = True

DEAD_ZONE_DEGREES = 9.0
MAX_DISPLAY_ANGLE = 45.0
ANGLE_SMOOTHING = 0.78  # higher = steadier but slightly slower

# Set to False when the game accelerates automatically.
AUTO_ACCELERATE = True

# With gesture throttle enabled, open hands accelerate and a fist brakes.
# This only applies when AUTO_ACCELERATE is False.
ENABLE_GESTURE_THROTTLE = True

# Use arrow keys by default. Replace with strings for WASD, for example:
# LEFT_KEY = "a"; RIGHT_KEY = "d"; ACCELERATE_KEY = "w"; BRAKE_KEY = "s"
LEFT_KEY = keyboard.Key.left
RIGHT_KEY = keyboard.Key.right
ACCELERATE_KEY = keyboard.Key.up
BRAKE_KEY = keyboard.Key.down

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
PALM_LANDMARKS = (0, 5, 9, 13, 17)
FINGER_CHAINS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


@dataclass
class SharedState:
    armed: bool = False
    quit_requested: bool = False
    calibration_requested: bool = False
    status_message: str = "Press F8 to arm keyboard control"
    lock: threading.Lock = field(default_factory=threading.Lock)

    def toggle_armed(self) -> bool:
        with self.lock:
            self.armed = not self.armed
            self.status_message = "Keyboard control ARMED" if self.armed else "Keyboard control DISARMED"
            return self.armed

    def request_calibration(self) -> None:
        with self.lock:
            self.calibration_requested = True
            self.status_message = "Calibration requested"

    def consume_calibration(self) -> bool:
        with self.lock:
            value = self.calibration_requested
            self.calibration_requested = False
            return value

    def request_quit(self) -> None:
        with self.lock:
            self.quit_requested = True

    def snapshot(self) -> tuple[bool, bool, str]:
        with self.lock:
            return self.armed, self.quit_requested, self.status_message

    def set_status(self, message: str) -> None:
        with self.lock:
            self.status_message = message


class KeyboardOutput:
    """Keeps a small set of virtual keys held and releases stale keys."""

    def __init__(self) -> None:
        self.controller = keyboard.Controller()
        self.held: set[object] = set()
        self.last_error: str | None = None
        self.lock = threading.RLock()

    def apply(self, desired: Iterable[object]) -> None:
        desired_set = set(desired)
        with self.lock:
            try:
                for key in self.held - desired_set:
                    self.controller.release(key)
                for key in desired_set - self.held:
                    self.controller.press(key)
                self.held = desired_set
                self.last_error = None
            except Exception as exc:  # OS permission/backend failures
                self.last_error = f"Keyboard output failed: {exc}"
                self.release_all()

    def release_all(self) -> None:
        with self.lock:
            for key in tuple(self.held):
                try:
                    self.controller.release(key)
                except Exception:
                    pass
            self.held.clear()


class GlobalControls:
    """F7 calibrates, F8 arms/disarms, and F9 quits."""

    def __init__(self, state: SharedState, output: KeyboardOutput) -> None:
        self.state = state
        self.output = output
        self.keys_down: set[object] = set()
        self.listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)

    def _on_press(self, key: object, injected: bool = False) -> None:
        if injected or key in self.keys_down:
            return
        self.keys_down.add(key)
        if key == keyboard.Key.f7:
            self.state.request_calibration()
        elif key == keyboard.Key.f8:
            armed = self.state.toggle_armed()
            if not armed:
                self.output.release_all()
        elif key == keyboard.Key.f9:
            self.state.request_quit()

    def _on_release(self, key: object, injected: bool = False) -> None:
        self.keys_down.discard(key)

    def start(self) -> None:
        self.listener.start()

    def stop(self) -> None:
        try:
            self.listener.stop()
        except Exception:
            pass


def ensure_model() -> Path:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading the MediaPipe hand model (one time, about 8 MB)...")
    try:
        request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "virtual-steering-wheel/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response, open(MODEL_PATH, "wb") as target:
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
    except (urllib.error.URLError, OSError) as exc:
        try:
            MODEL_PATH.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            "Could not download models/hand_landmarker.task. Check your internet connection "
            f"or download it manually from:\n{MODEL_URL}\n\nOriginal error: {exc}"
        ) from exc
    return MODEL_PATH


def distance(a: object, b: object) -> float:
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


def hand_is_open(landmarks: Sequence[object]) -> bool:
    """A rotation-tolerant estimate using wrist-to-joint distances."""
    wrist = landmarks[0]
    extended = 0
    for _, pip, _, tip in FINGER_CHAINS:
        if distance(wrist, landmarks[tip]) > distance(wrist, landmarks[pip]) * 1.12:
            extended += 1
    return extended >= 3


def normalized_to_pixel(landmark: object, width: int, height: int) -> tuple[int, int]:
    x = int(max(0.0, min(1.0, float(landmark.x))) * (width - 1))
    y = int(max(0.0, min(1.0, float(landmark.y))) * (height - 1))
    return x, y


def palm_center(landmarks: Sequence[object], width: int, height: int) -> tuple[int, int]:
    points = [normalized_to_pixel(landmarks[index], width, height) for index in PALM_LANDMARKS]
    return int(sum(x for x, _ in points) / len(points)), int(sum(y for _, y in points) / len(points))


def draw_hand(frame: object, landmarks: Sequence[object]) -> None:
    height, width = frame.shape[:2]
    points = [normalized_to_pixel(item, width, height) for item in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (235, 235, 235), 2, cv2.LINE_AA)
    for index, point in enumerate(points):
        radius = 5 if index in PALM_LANDMARKS else 3
        cv2.circle(frame, point, radius, (255, 190, 70), -1, cv2.LINE_AA)


def put_label(
    frame: object,
    text: str,
    position: tuple[int, int],
    scale: float = 0.7,
    thickness: int = 2,
    color: tuple[int, int, int] = (245, 245, 245),
) -> None:
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_wheel(frame: object, angle: float, direction: str) -> None:
    height, width = frame.shape[:2]
    center = (width - 92, height - 92)
    radius = 55
    cv2.circle(frame, center, radius, (245, 245, 245), 4, cv2.LINE_AA)
    cv2.circle(frame, center, 8, (245, 245, 245), -1, cv2.LINE_AA)

    display_angle = max(-MAX_DISPLAY_ANGLE, min(MAX_DISPLAY_ANGLE, angle))
    theta = math.radians(display_angle - 90.0)
    end = (
        int(center[0] + math.cos(theta) * (radius - 9)),
        int(center[1] + math.sin(theta) * (radius - 9)),
    )
    cv2.line(frame, center, end, (245, 245, 245), 5, cv2.LINE_AA)
    put_label(frame, direction, (center[0] - 48, center[1] + radius + 30), 0.65)


def determine_direction(angle: float) -> str:
    if angle > DEAD_ZONE_DEGREES:
        return "LEFT"
    if angle < -DEAD_ZONE_DEGREES:
        return "RIGHT"
    return "STRAIGHT"


def open_camera(index: int) -> cv2.VideoCapture:
    if sys.platform == "darwin":
        capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    elif os.name == "nt":
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(index)

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def main() -> int:
    try:
        model_path = ensure_model()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1

    capture = open_camera(CAMERA_INDEX)
    if not capture.isOpened():
        print(
            "Could not open the webcam. Close other camera apps, check camera permission, "
            "or change CAMERA_INDEX at the top of virtual_steering.py.",
            file=sys.stderr,
        )
        return 1

    state = SharedState()
    output = KeyboardOutput()
    controls = GlobalControls(state, output)
    controls.start()

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    neutral_angle = 0.0
    smoothed_angle = 0.0
    have_angle = False
    last_frame_time = time.perf_counter()
    fps = 0.0
    start_monotonic = time.monotonic()
    last_timestamp_ms = -1

    print("Virtual Steering Wheel")
    print("  F7 = calibrate straight")
    print("  F8 = arm/disarm keyboard output")
    print("  F9 = quit")
    print("Local preview keys: C, K, Q")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = capture.read()
                if not success or frame is None:
                    state.set_status("Camera frame unavailable")
                    time.sleep(0.02)
                    continue

                if MIRROR_CAMERA:
                    frame = cv2.flip(frame, 1)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((time.monotonic() - start_monotonic) * 1000)
                timestamp_ms = max(last_timestamp_ms + 1, timestamp_ms)
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                height, width = frame.shape[:2]
                hands = result.hand_landmarks if result else []
                for landmarks in hands:
                    draw_hand(frame, landmarks)

                direction = "NO HANDS"
                desired_keys: set[object] = set()
                current_angle: float | None = None
                open_states: list[bool] = []

                if len(hands) >= 2:
                    hand_data = []
                    for landmarks in hands[:2]:
                        center = palm_center(landmarks, width, height)
                        hand_data.append((center, landmarks))
                        open_states.append(hand_is_open(landmarks))

                    hand_data.sort(key=lambda item: item[0][0])
                    left_center = hand_data[0][0]
                    right_center = hand_data[1][0]

                    dx = max(1, right_center[0] - left_center[0])
                    dy = right_center[1] - left_center[1]
                    raw_angle = math.degrees(math.atan2(-dy, dx))

                    if state.consume_calibration():
                        neutral_angle = raw_angle
                        smoothed_angle = 0.0
                        have_angle = True
                        state.set_status(f"Straight calibrated at {neutral_angle:+.1f} deg")

                    relative_angle = raw_angle - neutral_angle
                    relative_angle = max(-70.0, min(70.0, relative_angle))
                    if not have_angle:
                        smoothed_angle = relative_angle
                        have_angle = True
                    else:
                        smoothed_angle = (
                            ANGLE_SMOOTHING * smoothed_angle
                            + (1.0 - ANGLE_SMOOTHING) * relative_angle
                        )
                    current_angle = smoothed_angle
                    direction = determine_direction(smoothed_angle)

                    cv2.line(frame, left_center, right_center, (80, 215, 255), 7, cv2.LINE_AA)
                    cv2.circle(frame, left_center, 12, (255, 125, 40), -1, cv2.LINE_AA)
                    cv2.circle(frame, right_center, 12, (70, 230, 90), -1, cv2.LINE_AA)

                    armed, _, _ = state.snapshot()
                    if armed:
                        if direction == "LEFT":
                            desired_keys.add(LEFT_KEY)
                        elif direction == "RIGHT":
                            desired_keys.add(RIGHT_KEY)

                        if AUTO_ACCELERATE:
                            desired_keys.add(ACCELERATE_KEY)
                        elif ENABLE_GESTURE_THROTTLE:
                            if all(open_states):
                                desired_keys.add(ACCELERATE_KEY)
                            elif not all(open_states):
                                desired_keys.add(BRAKE_KEY)
                else:
                    have_angle = False
                    # A pending calibration remains pending until two hands appear.

                armed, quit_requested, status_message = state.snapshot()
                if not armed:
                    desired_keys.clear()
                output.apply(desired_keys)

                if output.last_error:
                    status_message = output.last_error

                now = time.perf_counter()
                instantaneous_fps = 1.0 / max(now - last_frame_time, 1e-6)
                fps = instantaneous_fps if fps == 0.0 else fps * 0.90 + instantaneous_fps * 0.10
                last_frame_time = now

                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (width, 105), (15, 18, 22), -1)
                cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

                state_color = (70, 220, 90) if armed else (90, 90, 255)
                put_label(frame, "BOTH HANDS DETECTED" if len(hands) >= 2 else "SHOW BOTH HANDS", (18, 31), 0.72, color=(90, 235, 120) if len(hands) >= 2 else (90, 190, 255))
                put_label(frame, f"CONTROL: {'ARMED' if armed else 'DISARMED'}", (18, 62), 0.68, color=state_color)
                put_label(frame, "F7 calibrate | F8 arm | F9 quit", (18, 91), 0.52, 1, (220, 220, 220))
                put_label(frame, f"FPS: {fps:4.1f}", (width - 145, 31), 0.62, 2, (80, 220, 255))

                if current_angle is not None:
                    put_label(frame, f"{direction}  {current_angle:+.1f} deg", (width // 2 - 125, height - 28), 0.82, 2, (245, 245, 245))
                    draw_wheel(frame, current_angle, direction)
                else:
                    put_label(frame, "Hold two open hands like a steering wheel", (width // 2 - 230, height - 28), 0.67)
                    draw_wheel(frame, 0.0, "WAITING")

                if status_message:
                    put_label(frame, status_message[:70], (18, height - 23), 0.52, 1, (205, 205, 205))

                cv2.imshow("Virtual Steering Wheel", frame)
                local_key = cv2.waitKey(1) & 0xFF
                if local_key in (ord("q"), 27):
                    state.request_quit()
                elif local_key == ord("k"):
                    armed_now = state.toggle_armed()
                    if not armed_now:
                        output.release_all()
                elif local_key == ord("c"):
                    state.request_calibration()

                if quit_requested or state.snapshot()[1]:
                    break

    except KeyboardInterrupt:
        pass
    finally:
        output.release_all()
        controls.stop()
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
