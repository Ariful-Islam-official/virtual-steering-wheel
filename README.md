# Virtual Steering Wheel

A laptop-webcam steering controller similar to the reference image. MediaPipe detects two hands, the line between the palm centers becomes the virtual wheel, and the program sends left/right keyboard input to a racing game.

## What it does

- Two-hand tracking with 21 landmarks per hand
- Smoothed steering angle and dead zone
- On-screen skeleton, hand-center bar, direction, angle, FPS, and wheel graphic
- Arrow-key output for racing games
- Optional automatic acceleration or open-hand/fist throttle
- Starts **disarmed** so it does not type into another app accidentally

## Requirements

- Python 3.10, 3.11, or 3.12 recommended
- A laptop webcam
- Internet on the first run to download the official MediaPipe hand model (about 8 MB)

## Install

### macOS / Linux

```bash
cd virtual_steering_wheel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python virtual_steering.py
```

### Windows

```powershell
cd virtual_steering_wheel
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python virtual_steering.py
```

## Controls

| Key | Action |
|---|---|
| F7 | Calibrate the current hand position as straight |
| F8 | Arm or disarm keyboard output |
| F9 | Quit |
| C / K / Q | Same actions when the preview window is focused |

On some Mac keyboards, hold **Fn** when pressing F7/F8/F9.

## How to use it with a game

1. Start the script and hold both palms toward the webcam as if gripping a wheel.
2. Keep the hands level and press **F7** to calibrate straight.
3. Press **F8**. The overlay should say `CONTROL: ARMED`.
4. Switch to the game. The controller keeps running globally.
5. Tilt the imaginary wheel to steer. Removing a hand releases all virtual keys.
6. Press **F8** to disarm or **F9** to quit.

## Permissions

### macOS

Allow the Terminal or Python app in:

- **System Settings > Privacy & Security > Camera**
- **System Settings > Privacy & Security > Accessibility**

Camera permission is needed for tracking; Accessibility permission is needed to send keys to a game.

### Windows

Enable camera access under **Settings > Privacy & security > Camera**. Some games, especially games using anti-cheat or low-level DirectInput, may ignore synthetic keys from `pynput`.

## Configuration

Edit the constants near the top of `virtual_steering.py`:

```python
AUTO_ACCELERATE = True
DEAD_ZONE_DEGREES = 9.0
ANGLE_SMOOTHING = 0.78
```

For WASD controls:

```python
LEFT_KEY = "a"
RIGHT_KEY = "d"
ACCELERATE_KEY = "w"
BRAKE_KEY = "s"
```

Set `AUTO_ACCELERATE = False` to use gestures: two open hands accelerate; closing either hand applies brake.

## Troubleshooting

- **No camera:** close Zoom/Meet/Photo Booth and try `CAMERA_INDEX = 1`.
- **Steering reversed:** swap `LEFT_KEY` and `RIGHT_KEY`, or change the sign of `raw_angle` in the code.
- **Jitter:** increase `ANGLE_SMOOTHING` to about `0.85` or raise `DEAD_ZONE_DEGREES`.
- **Keys do not reach the game:** verify Accessibility permission. Some games reject software-generated keyboard events.
- **Function keys change volume/brightness:** hold Fn, or use C/K/Q while the preview has focus.
