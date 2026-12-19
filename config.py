"""
Configuration parameters for AI Virtual Mouse.
All thresholds, camera settings, and gesture timings are defined here.
"""

import pyautogui

# Disable PyAutoGUI fail-safe pause for smooth real-time control
pyautogui.PAUSE = 0.0001
pyautogui.FAILSAFE = False

# --- Display Settings ---
SCREEN_WIDTH, SCREEN_HEIGHT = pyautogui.size()

# --- Camera Settings ---
CAMERA_INDEX = 0
CAM_WIDTH = 640
CAM_HEIGHT = 480
TARGET_FPS = 30

# --- Interactive Tracking Zone (Margins) ---
# Defines an active inner rectangle inside the camera feed.
# Frame margins allow comfortable hand movement to reach all screen edges.
FRAME_MARGIN_X = 115
FRAME_MARGIN_Y = 85

# --- Cursor Speed & Adaptive Smoothing ---
# Speed multiplier to boost navigation speed across displays
CURSOR_SPEED_MULTIPLIER = 1.30

# Adaptive velocity-based smoothing:
# When moving slowly (fine aiming), alpha = SMOOTHING_MIN (smooth, rock-steady, zero jitter)
# When moving fast (swiping across screen), alpha scales up to SMOOTHING_MAX (instant, zero lag)
SMOOTHING_MIN = 0.35
SMOOTHING_MAX = 0.88

# --- Gesture Distance Thresholds (Baseline at ~95px palm size, scaled dynamically) ---
# Distance between Thumb Tip (ID 4) and Index Tip (ID 8) for Left Click
LEFT_CLICK_PINCH_THRESH = 46
LEFT_PINCH_RELEASE_THRESH = 60  # Hysteresis buffer to avoid flickering

# --- Gesture Timings & Deadzones ---
LEFT_CLICK_COOLDOWN = 0.25           # Debounce between consecutive pinches
RIGHT_CLICK_DELAY = 0.15             # Brief stationary recognition delay to confirm right click vs scroll
PAUSE_HOLD_TIME = 0.60               # Hold open palm to toggle pause/resume
SCROLL_COOLDOWN = 0.04               # Minimum time interval between scroll steps
SCROLL_SPEED = 24                    # Mouse wheel units per scroll step
SCROLL_DEADZONE = 6                  # Pixel movement threshold before scrolling activates

# --- Visual Overlay Colors (BGR format for OpenCV) ---
COLOR_ACTIVE_BOX = (255, 140, 0)     # Vibrant blue/cyan active zone boundary
COLOR_POINTER = (0, 255, 255)        # Yellow for tracking fingertip
COLOR_CLICK = (0, 255, 0)            # Green when left clicked
COLOR_RIGHT_CLICK = (255, 0, 255)    # Magenta when right clicked
COLOR_SCROLL = (255, 255, 0)         # Cyan when scrolling
COLOR_PAUSED = (0, 0, 255)           # Red when system is paused
COLOR_TEXT = (255, 255, 255)         # White
COLOR_BG_CARD = (30, 30, 30)         # Dark grey for HUD backgrounds

