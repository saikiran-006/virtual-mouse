"""
AI Virtual Mouse using Hand Gesture Recognition
Main Application Entry Point.

Controls:
1. Move Cursor: Track Index Fingertip (Index finger raised)
2. Left Click: Touch Thumb and Index Fingertip (One click per pinch)
3. Right Click: Raise Index and Middle Fingers (One click on recognition)
4. Scroll: Keep Index and Middle Fingers raised and move hand up/down
5. Pause/Resume: Show Open Palm briefly (or press 'P')
- Exit: Press 'ESC'
"""

import sys
import time
import cv2
import numpy as np

import config
from hand_detector import HandDetector
from gesture_controller import GestureController


def draw_hud(img, fps: float, controller: GestureController):
    """
    Renders an elegant head-up display (HUD) showing system state,
    gesture feedback, hold-to-pause progress, and FPS counter.
    """
    h, w, _ = img.shape

    # --- Top Status Card ---
    overlay = img.copy()
    cv2.rectangle(overlay, (15, 12), (360, 102), (20, 20, 20), cv2.FILLED)
    cv2.rectangle(overlay, (15, 12), (360, 102), (80, 80, 80), 1)

    alpha = 0.75
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    # Status / Action Badge
    action_text = controller.get_action_message()

    if controller.is_paused:
        badge_color = config.COLOR_PAUSED
        status_label = "STATUS: PAUSED"
    elif "LEFT CLICK" in action_text:
        badge_color = config.COLOR_CLICK
        status_label = f"ACTION: {action_text}"
    elif "RIGHT CLICK" in action_text:
        badge_color = config.COLOR_RIGHT_CLICK
        status_label = f"ACTION: {action_text}"
    elif "SCROLL" in action_text:
        badge_color = config.COLOR_SCROLL
        status_label = f"ACTION: {action_text}"
    else:
        badge_color = (0, 200, 255)
        status_label = f"ACTION: {action_text}"

    cv2.circle(img, (35, 38), 8, badge_color, cv2.FILLED)
    cv2.putText(
        img,
        status_label,
        (55, 43),
        cv2.FONT_HERSHEY_DUPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # FPS Display & Screen resolution
    fps_text = f"FPS: {int(fps)}"
    cv2.putText(
        img,
        fps_text,
        (35, 70),
        cv2.FONT_HERSHEY_DUPLEX,
        0.50,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )

    res_text = f"Screen: {config.SCREEN_WIDTH}x{config.SCREEN_HEIGHT}"
    cv2.putText(
        img,
        res_text,
        (130, 70),
        cv2.FONT_HERSHEY_DUPLEX,
        0.44,
        (150, 150, 150),
        1,
        cv2.LINE_AA,
    )

    # Pause / Resume Hold Progress Bar
    if controller.pause_progress > 0.05:
        progress_pct = int(controller.pause_progress * 100)
        bar_x = 35
        bar_y = 86
        bar_w = 300
        bar_h = 8
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), cv2.FILLED)
        fill_w = int(bar_w * controller.pause_progress)
        bar_color = (0, 165, 255) if not controller.is_paused else (0, 255, 0)
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, cv2.FILLED)
        action_name = "Resume" if controller.is_paused else "Pause"
        cv2.putText(
            img,
            f"Holding Palm to {action_name}: {progress_pct}%",
            (bar_x, bar_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # --- Bottom Quick Help Bar ---
    bottom_overlay = img.copy()
    cv2.rectangle(bottom_overlay, (15, h - 38), (w - 15, h - 12), (20, 20, 20), cv2.FILLED)
    cv2.rectangle(bottom_overlay, (15, h - 38), (w - 15, h - 12), (60, 60, 60), 1)
    cv2.addWeighted(bottom_overlay, alpha, img, 1 - alpha, 0, img)

    help_str = "ESC: Exit | P: Pause | Pinch: Left Click | 2-Fingers: Right Click / Scroll | Palm: Pause"
    cv2.putText(
        img,
        help_str,
        (25, h - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.39,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def initialize_camera():
    """
    Attempts to initialize the webcam with fallback indices.
    """
    camera_indices = [config.CAMERA_INDEX, 1, 2, 0]
    seen = set()
    camera_indices = [x for x in camera_indices if not (x in seen or seen.add(x))]

    cap = None
    for idx in camera_indices:
        print(f"[Info] Attempting to connect to camera index {idx}...")
        test_cap = cv2.VideoCapture(idx)
        if test_cap is not None and test_cap.isOpened():
            ret, _ = test_cap.read()
            if ret:
                cap = test_cap
                print(f"[Success] Successfully opened camera at index {idx}.")
                break
            test_cap.release()

    if cap is None:
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.TARGET_FPS)
    return cap


def main():
    print("=" * 60)
    print("  AI Virtual Mouse - Simple & Reliable Gestures")
    print("=" * 60)
    print(f"[*] Monitor Resolution: {config.SCREEN_WIDTH} x {config.SCREEN_HEIGHT}")
    print("[*] Initializing Camera and MediaPipe Hands Tracker...")

    cap = initialize_camera()
    if cap is None:
        print(
            "\n[Error] Unable to access any webcam.\n"
            "Please verify that your webcam is connected, enabled in Windows Privacy Settings,\n"
            "and not being used by another application (e.g., Zoom, Teams, Camera app)."
        )
        sys.exit(1)

    detector = HandDetector(max_hands=1, detection_con=0.70, track_con=0.70)
    controller = GestureController()

    prev_frame_time = time.time()
    fps = 0.0

    window_name = "AI Virtual Mouse - Gesture Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    print("[*] Virtual Mouse is running! Press ESC in the camera window to exit.")

    try:
        while True:
            success, img = cap.read()
            if not success or img is None:
                print("[Warning] Frame capture missed or camera disconnected. Retrying...")
                time.sleep(0.02)
                continue

            # 1. Flip horizontally for mirror display
            img = cv2.flip(img, 1)
            h, w, _ = img.shape

            # 2. Draw active interaction bounding box
            cv2.rectangle(
                img,
                (config.FRAME_MARGIN_X, config.FRAME_MARGIN_Y),
                (w - config.FRAME_MARGIN_X, h - config.FRAME_MARGIN_Y),
                config.COLOR_ACTIVE_BOX,
                2,
            )

            # 3. Detect Hand and Extract Landmarks
            img = detector.find_hands(img, draw=True)
            lm_list, bbox = detector.find_positions(img)

            if len(lm_list) != 0:
                fingers = detector.fingers_up(lm_list)

                index_x, index_y = lm_list[8][1], lm_list[8][2]
                thumb_x, thumb_y = lm_list[4][1], lm_list[4][2]
                middle_x, middle_y = lm_list[12][1], lm_list[12][2]

                # Visual pointer on index fingertip
                cv2.circle(img, (index_x, index_y), 9, config.COLOR_POINTER, cv2.FILLED)
                cv2.circle(img, (index_x, index_y), 13, config.COLOR_POINTER, 2)

                # Process all 5 gestures
                controller.process(lm_list, fingers, detector, img.shape)

                palm_size = detector.get_palm_size(lm_list)
                scale = max(0.8, min(1.8, palm_size / 90.0))

                # Visual indicator for Left Pinch Click
                left_pinch_dist = np.hypot(index_x - thumb_x, index_y - thumb_y)
                if left_pinch_dist < config.LEFT_PINCH_RELEASE_THRESH * scale:
                    cv2.line(img, (thumb_x, thumb_y), (index_x, index_y), config.COLOR_CLICK, 3)
                    cv2.circle(
                        img,
                        ((thumb_x + index_x) // 2, (thumb_y + index_y) // 2),
                        8,
                        config.COLOR_CLICK,
                        cv2.FILLED,
                    )

                # Visual indicator for Two-Finger State (Right Click / Scroll)
                if controller.two_fingers_up:
                    tf_color = config.COLOR_SCROLL if "SCROLL" in controller.display_message else config.COLOR_RIGHT_CLICK
                    cv2.line(img, (index_x, index_y), (middle_x, middle_y), tf_color, 3)
                    cv2.circle(
                        img,
                        ((index_x + middle_x) // 2, (index_y + middle_y) // 2),
                        7,
                        tf_color,
                        cv2.FILLED,
                    )
            else:
                # Hand lost / poor tracking: safely reset states
                controller.release_all()

            # 4. Calculate smoothed FPS
            curr_frame_time = time.time()
            time_diff = curr_frame_time - prev_frame_time
            if time_diff > 0:
                current_fps = 1.0 / time_diff
                fps = (0.9 * fps) + (0.1 * current_fps) if fps > 0 else current_fps
            prev_frame_time = curr_frame_time

            # 5. Render HUD Overlay
            draw_hud(img, fps, controller)

            # 6. Display Video Feed
            cv2.imshow(window_name, img)

            # 7. Keyboard Controls
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC key
                print("\n[Exit] ESC pressed. Safely terminating...")
                break
            elif key == ord('p') or key == ord('P'):
                controller.toggle_pause()
                print(f"[State] System paused: {controller.is_paused}")

    except KeyboardInterrupt:
        print("\n[Exit] KeyboardInterrupt detected. Safely terminating...")
    finally:
        # Ensure complete release of mouse states and hardware
        controller.release_all()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("[*] Cleanup complete. Virtual Mouse terminated safely.")


if __name__ == "__main__":
    main()
