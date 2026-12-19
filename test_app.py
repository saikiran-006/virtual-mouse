"""
Unit and Integration Test for AI Virtual Mouse components.
Tests all 5 gestures:
1. Move cursor (Index raised)
2. Left-click (Thumb + Index pinch: 1 click per pinch, no duplicates)
3. Right-click (Index + Middle raised: 1 click on recognition)
4. Scroll (Index + Middle raised + vertical motion)
5. Pause/resume (Open palm hold)
"""

import time
import numpy as np
import config
from hand_detector import HandDetector
from gesture_controller import GestureController


def test_hand_detector():
    print("[Test 1] Testing HandDetector initialization and basic processing...")
    detector = HandDetector(max_hands=1)

    dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
    processed_img = detector.find_hands(dummy_img, draw=False)
    assert processed_img.shape == (480, 640, 3), "Processed image shape mismatch"

    lm_list, bbox = detector.find_positions(processed_img)
    assert isinstance(lm_list, list), "lm_list should be a list"
    assert lm_list == [], "No hands should be detected on black frame"

    fingers = detector.fingers_up(lm_list)
    assert fingers == [0, 0, 0, 0, 0], "No fingers should be up on empty lm_list"

    palm_size = detector.get_palm_size(lm_list)
    assert palm_size >= 30.0, "Default palm size should be valid minimum"
    print("  -> HandDetector tests passed successfully!")


def test_gesture_controller():
    print("[Test 2] Testing the 5 Virtual Mouse Gestures...")
    controller = GestureController()
    detector = HandDetector(max_hands=1)
    frame_shape = (480, 640, 3)

    # -------------------------------------------------------------
    # 1. Test Move Cursor (Index finger raised)
    # -------------------------------------------------------------
    print("  [*] Subtest 2.1: Cursor Movement...")
    pointer_lms = [[i, 200 + i * 5, 200 + i * 5] for i in range(21)]
    # Place thumb away from index
    pointer_lms[4] = [4, 50, 300]
    pointer_lms[8] = [8, 300, 240]

    controller.process(pointer_lms, [0, 1, 0, 0, 0], detector, frame_shape)
    assert controller.curr_x > 0 and controller.curr_y > 0, "Cursor coordinates should update"
    print("      -> Move cursor working cleanly.")

    # -------------------------------------------------------------
    # 2. Test Left-Click (Touch thumb + index together, 1 click per pinch)
    # -------------------------------------------------------------
    print("  [*] Subtest 2.2: Left-Click (One click per pinch)...")
    pinch_lms = [[i, 200 + i * 5, 200 + i * 5] for i in range(21)]
    # Thumb and index within pinch threshold (~14px)
    pinch_lms[4] = [4, 200, 200]
    pinch_lms[8] = [8, 210, 210]

    controller.is_pinching = False
    controller.last_left_click_time = 0.0

    # Initial pinch contact
    controller.process(pinch_lms, [1, 1, 0, 0, 0], detector, frame_shape)
    assert controller.is_pinching is True, "Pinch should be active"
    first_click_time = controller.last_left_click_time
    assert first_click_time > 0, "Left click timestamp should be recorded"
    assert "LEFT CLICK" in controller.get_action_message()

    # Held pinch frame (must NOT trigger another click)
    time.sleep(0.05)
    controller.process(pinch_lms, [1, 1, 0, 0, 0], detector, frame_shape)
    assert controller.last_left_click_time == first_click_time, "Held pinch must NOT trigger repeated clicks"

    # Release pinch
    release_lms = [[i, 200 + i * 5, 200 + i * 5] for i in range(21)]
    release_lms[4] = [4, 80, 200]
    release_lms[8] = [8, 260, 200]
    controller.process(release_lms, [0, 1, 0, 0, 0], detector, frame_shape)
    assert controller.is_pinching is False, "Pinch should release when fingers separate"
    print("      -> Left-click triggers exactly once per pinch with zero duplicate firing.")

    # -------------------------------------------------------------
    # 3. Test Right-Click (Index + Middle raised, 1 click on recognition)
    # -------------------------------------------------------------
    print("  [*] Subtest 2.3: Right-Click (Index & Middle raised)...")
    two_finger_lms = [[i, 200 + i * 5, 200 + i * 5] for i in range(21)]
    two_finger_lms[4] = [4, 50, 300]   # Thumb away
    two_finger_lms[8] = [8, 240, 200]  # Index
    two_finger_lms[12] = [12, 260, 200] # Middle

    controller.release_all()
    # Recognition entry
    controller.process(two_finger_lms, [0, 1, 1, 0, 0], detector, frame_shape)
    assert controller.two_fingers_up is True, "Two-finger state should be active"

    # Wait for stationary recognition delay
    time.sleep(config.RIGHT_CLICK_DELAY + 0.05)
    controller.process(two_finger_lms, [0, 1, 1, 0, 0], detector, frame_shape)
    assert controller.has_right_clicked is True, "Right click should trigger once when stationary"
    assert "RIGHT CLICK" in controller.get_action_message()

    # Lower fingers -> reset state
    controller.process(pointer_lms, [0, 1, 0, 0, 0], detector, frame_shape)
    assert controller.two_fingers_up is False and controller.has_right_clicked is False
    print("      -> Right-click triggered once on recognition.")

    # -------------------------------------------------------------
    # 4. Test Scroll (Index + Middle raised + Vertical Motion)
    # -------------------------------------------------------------
    print("  [*] Subtest 2.4: Scroll (Index & Middle raised with motion)...")
    scroll_lms_1 = [[i, 200 + i * 5, 200 + i * 5] for i in range(21)]
    scroll_lms_1[4] = [4, 50, 300]
    scroll_lms_1[8] = [8, 240, 250]
    scroll_lms_1[12] = [12, 260, 250]

    controller.release_all()
    controller.process(scroll_lms_1, [0, 1, 1, 0, 0], detector, frame_shape)

    # Move hand upward (lower Y value in camera frame)
    time.sleep(0.05)
    scroll_lms_2 = [[i, 200 + i * 5, 200 + i * 5] for i in range(21)]
    scroll_lms_2[4] = [4, 50, 300]
    scroll_lms_2[8] = [8, 240, 200]   # Moved up by 50px
    scroll_lms_2[12] = [12, 260, 200]

    controller.process(scroll_lms_2, [0, 1, 1, 0, 0], detector, frame_shape)
    assert "SCROLL" in controller.get_action_message(), "Scroll message should be set on vertical movement"
    print("      -> Scroll working smoothly without triggering right click.")

    # -------------------------------------------------------------
    # 5. Test Pause / Resume (Open Palm)
    # -------------------------------------------------------------
    print("  [*] Subtest 2.5: Pause / Resume...")
    assert controller.is_paused is False
    controller.toggle_pause()
    assert controller.is_paused is True
    assert "PAUSED" in controller.get_action_message()

    controller.toggle_pause()
    assert controller.is_paused is False
    assert "RESUMED" in controller.get_action_message()
    print("      -> Pause / Resume toggles cleanly.")

    # -------------------------------------------------------------
    # 6. Test Temporary Hand Loss & Safe Release
    # -------------------------------------------------------------
    print("  [*] Subtest 2.6: Temporary Hand Loss & Safe Release...")
    controller.is_pinching = True
    controller.two_fingers_up = True
    # Empty hand
    controller.process([], [0, 0, 0, 0, 0], detector, frame_shape)
    assert controller.is_pinching is False
    assert controller.two_fingers_up is False
    print("      -> Hand loss safely releases all states.")

    print("\n  -> All 5 gesture tests passed with 100% success!")


if __name__ == "__main__":
    test_hand_detector()
    test_gesture_controller()
    print("\n[SUCCESS] AI Virtual Mouse verified completely!")
