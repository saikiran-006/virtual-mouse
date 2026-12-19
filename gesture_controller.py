"""
Gesture Controller Module for AI Virtual Mouse.
Implements 5 reliable, essential gestures:
1. Move cursor: Track index fingertip when index finger is raised
2. Left-click: Touch thumb and index fingertip together (one click per pinch)
3. Right-click: Raise index and middle fingers (one right-click when first recognized)
4. Scroll: Keep index and middle fingers raised and move hand up/down
5. Pause/resume: Show an open palm and hold briefly to toggle mouse control
"""

import sys
import time
import math
import ctypes
import numpy as np
import pyautogui

import config

# Low-latency Windows OS mouse controller using ctypes
IS_WINDOWS = sys.platform.startswith("win")
if IS_WINDOWS:
    user32 = ctypes.windll.user32
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_WHEEL = 0x0800


class GestureController:
    """
    Manages mouse state, smoothing filters, and maps the 5 hand gestures to OS mouse events.
    """

    def __init__(self):
        # Current and previous smoothed cursor coordinates
        self.prev_x = float(config.SCREEN_WIDTH // 2)
        self.prev_y = float(config.SCREEN_HEIGHT // 2)
        self.curr_x = self.prev_x
        self.curr_y = self.prev_y

        # Anchor coordinates during pinch to eliminate click jitter
        self.anchor_x = self.prev_x
        self.anchor_y = self.prev_y

        # Gesture State Flags
        self.is_paused = False
        self.is_pinching = False
        self.two_fingers_up = False
        self.has_right_clicked = False

        # Timers and Timestamps
        self.last_left_click_time = 0.0
        self.two_finger_entry_time = 0.0
        self.two_finger_start_y = None
        self.prev_scroll_y = None
        self.last_scroll_time = 0.0
        self.pause_start_time = 0.0
        self.last_pause_toggle_time = 0.0
        self.pause_progress = 0.0

        # HUD display message
        self.display_message = "Ready"
        self.action_display_time = time.time()

    # -------------------------------------------------------------------------
    # Direct Low-Latency Hardware Mouse Actions
    # -------------------------------------------------------------------------
    def move_cursor(self, x: int, y: int):
        """Moves cursor with zero latency using Win32 SetCursorPos."""
        cx = max(1, min(config.SCREEN_WIDTH - 2, int(x)))
        cy = max(1, min(config.SCREEN_HEIGHT - 2, int(y)))
        if IS_WINDOWS:
            user32.SetCursorPos(cx, cy)
        else:
            pyautogui.moveTo(cx, cy)

    def mouse_left_click(self):
        """Dispatches an instantaneous left click."""
        if IS_WINDOWS:
            user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        else:
            pyautogui.click()

    def mouse_right_click(self):
        """Dispatches an instantaneous right click."""
        if IS_WINDOWS:
            user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
            user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        else:
            pyautogui.rightClick()

    def mouse_scroll_wheel(self, units: int):
        """Sends native Windows mouse wheel scroll event."""
        if IS_WINDOWS:
            user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, int(units), 0)
        else:
            pyautogui.scroll(int(units))

    # -------------------------------------------------------------------------
    # UI and State Helpers
    # -------------------------------------------------------------------------
    def set_action_message(self, message: str):
        """Sets a brief HUD feedback message."""
        self.display_message = message
        self.action_display_time = time.time()

    def get_action_message(self) -> str:
        """Returns the current action message or default state."""
        if time.time() - self.action_display_time < 0.6:
            return self.display_message
        if self.is_paused:
            return "PAUSED (Show open palm to resume)"
        return "Cursor Ready"

    def toggle_pause(self):
        """Toggles the pause/resume state."""
        self.is_paused = not self.is_paused
        self.release_all()
        if self.is_paused:
            self.set_action_message("PAUSED")
        else:
            self.set_action_message("RESUMED")

    def release_all(self):
        """Safely resets all active gesture states."""
        self.is_pinching = False
        self.two_fingers_up = False
        self.has_right_clicked = False
        self.prev_scroll_y = None
        self.two_finger_start_y = None
        self.pause_progress = 0.0

    # -------------------------------------------------------------------------
    # Adaptive Velocity-Based Coordinate Smoothing
    # -------------------------------------------------------------------------
    def smooth_coordinates(self, target_x: float, target_y: float):
        """
        Dynamically adjusts smoothing alpha based on movement speed:
        - Fine aiming (slow): alpha = SMOOTHING_MIN (smooth, zero jitter)
        - Fast movement: alpha scales up to SMOOTHING_MAX (snappy response, zero lag)
        """
        center_x = config.SCREEN_WIDTH / 2.0
        center_y = config.SCREEN_HEIGHT / 2.0
        expanded_x = center_x + (target_x - center_x) * config.CURSOR_SPEED_MULTIPLIER
        expanded_y = center_y + (target_y - center_y) * config.CURSOR_SPEED_MULTIPLIER

        target_x = max(1.0, min(config.SCREEN_WIDTH - 2.0, expanded_x))
        target_y = max(1.0, min(config.SCREEN_HEIGHT - 2.0, expanded_y))

        dx = target_x - self.prev_x
        dy = target_y - self.prev_y
        dist = math.hypot(dx, dy)

        speed_ratio = min(1.0, dist / 40.0)
        alpha = config.SMOOTHING_MIN + (config.SMOOTHING_MAX - config.SMOOTHING_MIN) * (speed_ratio ** 1.3)

        self.curr_x = self.prev_x + dx * alpha
        self.curr_y = self.prev_y + dy * alpha

        self.prev_x = self.curr_x
        self.prev_y = self.curr_y

        return int(self.curr_x), int(self.curr_y)

    # -------------------------------------------------------------------------
    # Main Gesture Evaluation Pipeline
    # -------------------------------------------------------------------------
    def process(self, lm_list: list, fingers: list, detector, frame_shape: tuple):
        """
        Processes detected hand landmarks and finger poses into mouse actions.
        Args:
            lm_list: 21 landmark positions [[id, cx, cy], ...]
            fingers: List of 5 states [Thumb, Index, Middle, Ring, Pinky] (1 or 0)
            detector: HandDetector instance
            frame_shape: (height, width, channels)
        """
        if not lm_list or len(lm_list) < 21:
            self.release_all()
            return

        now = time.time()
        h, w, _ = frame_shape

        # Scale factor based on user's hand distance from camera
        palm_size = detector.get_palm_size(lm_list)
        scale = max(0.8, min(1.8, palm_size / 90.0))

        left_pinch_thresh = config.LEFT_CLICK_PINCH_THRESH * scale
        left_release_thresh = config.LEFT_PINCH_RELEASE_THRESH * scale

        # ---------------------------------------------------------------------
        # Gesture 5: PAUSE / RESUME - Open Palm (All 5 or 4 main fingers up)
        # ---------------------------------------------------------------------
        is_open_palm = (fingers == [1, 1, 1, 1, 1]) or (fingers[1:] == [1, 1, 1, 1])
        if is_open_palm:
            if self.pause_start_time == 0.0:
                self.pause_start_time = now
            elapsed = now - self.pause_start_time
            self.pause_progress = min(1.0, elapsed / config.PAUSE_HOLD_TIME)

            if (elapsed >= config.PAUSE_HOLD_TIME) and (now - self.last_pause_toggle_time >= 1.5):
                self.toggle_pause()
                self.last_pause_toggle_time = now
                self.pause_start_time = 0.0
                self.pause_progress = 0.0
                return
        else:
            self.pause_start_time = 0.0
            self.pause_progress = 0.0

        if self.is_paused:
            self.release_all()
            return

        # Fingertip coordinates
        index_x, index_y = lm_list[8][1], lm_list[8][2]
        thumb_x, thumb_y = lm_list[4][1], lm_list[4][2]
        middle_x, middle_y = lm_list[12][1], lm_list[12][2]

        dist_left_pinch = math.hypot(index_x - thumb_x, index_y - thumb_y)

        # ---------------------------------------------------------------------
        # Gesture 2: LEFT-CLICK - Touch Thumb and Index fingertip together
        # (Trigger ONLY ONE click per pinch, freeze cursor on target)
        # ---------------------------------------------------------------------
        if dist_left_pinch < left_pinch_thresh:
            if not self.is_pinching:
                # Initial pinch contact: trigger exactly one left click
                self.is_pinching = True
                self.anchor_x = self.curr_x
                self.anchor_y = self.curr_y

                if (now - self.last_left_click_time) > config.LEFT_CLICK_COOLDOWN:
                    try:
                        self.mouse_left_click()
                        self.set_action_message("LEFT CLICK")
                        self.last_left_click_time = now
                    except Exception as e:
                        print(f"[Left Click Error] {e}")

            # Keep cursor stable at anchor during pinch
            self.move_cursor(int(self.anchor_x), int(self.anchor_y))

            # Reset two-finger states
            self.two_fingers_up = False
            self.prev_scroll_y = None
            self.has_right_clicked = False
            return

        elif dist_left_pinch > left_release_thresh:
            self.is_pinching = False

        # ---------------------------------------------------------------------
        # Gesture 3 & 4: RIGHT-CLICK & SCROLL - Index and Middle fingers raised
        # ---------------------------------------------------------------------
        is_two_fingers = (
            fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0
        )

        if is_two_fingers and not self.is_pinching:
            mid_y = (index_y + middle_y) // 2

            if not self.two_fingers_up:
                # Gesture first recognized!
                self.two_fingers_up = True
                self.two_finger_entry_time = now
                self.two_finger_start_y = mid_y
                self.prev_scroll_y = mid_y
                self.has_right_clicked = False

            # Check for vertical movement (Gesture 4: Scroll)
            if self.prev_scroll_y is not None:
                dy = mid_y - self.prev_scroll_y
                if abs(dy) >= config.SCROLL_DEADZONE and (now - self.last_scroll_time > config.SCROLL_COOLDOWN):
                    direction = 1 if dy < 0 else -1
                    scroll_amount = direction * int(max(1.0, abs(dy) / 2.5) * config.SCROLL_SPEED)
                    try:
                        self.mouse_scroll_wheel(scroll_amount)
                        dir_label = "UP" if direction > 0 else "DOWN"
                        self.set_action_message(f"SCROLL {dir_label}")
                        self.last_scroll_time = now
                        self.prev_scroll_y = mid_y
                        # Scrolling movement suppresses right-click to avoid popup menus during scroll
                        self.has_right_clicked = True
                    except Exception as e:
                        print(f"[Scroll Error] {e}")

            # If hand remains stationary, trigger one right click (Gesture 3: Right-click)
            if not self.has_right_clicked:
                if (now - self.two_finger_entry_time >= config.RIGHT_CLICK_DELAY):
                    try:
                        self.mouse_right_click()
                        self.has_right_clicked = True
                        self.set_action_message("RIGHT CLICK")
                    except Exception as e:
                        print(f"[Right Click Error] {e}")
            return
        else:
            self.two_fingers_up = False
            self.two_finger_start_y = None
            self.prev_scroll_y = None
            self.has_right_clicked = False

        # ---------------------------------------------------------------------
        # Gesture 1: MOVE CURSOR - Track Index fingertip when Index is raised
        # ---------------------------------------------------------------------
        is_pointer = (
            fingers[1] == 1 and fingers[2] == 0 and fingers[3] == 0 and fingers[4] == 0
        )

        if is_pointer:
            x_mapped = np.interp(
                index_x,
                [config.FRAME_MARGIN_X, w - config.FRAME_MARGIN_X],
                [0, config.SCREEN_WIDTH],
            )
            y_mapped = np.interp(
                index_y,
                [config.FRAME_MARGIN_Y, h - config.FRAME_MARGIN_Y],
                [0, config.SCREEN_HEIGHT],
            )

            smooth_x, smooth_y = self.smooth_coordinates(x_mapped, y_mapped)

            try:
                self.move_cursor(smooth_x, smooth_y)
            except Exception as e:
                print(f"[Move Error] {e}")
