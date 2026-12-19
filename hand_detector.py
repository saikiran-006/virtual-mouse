"""
Hand Tracking Module using MediaPipe Hands.
Provides robust hand landmark extraction, finger state detection, and distance measurement.
"""

import math
import cv2
import mediapipe as mp
import numpy as np


class HandDetector:
    """
    A wrapper around MediaPipe Hands for real-time tracking,
    finger state classification, and Euclidean distance computation.
    """

    def __init__(
        self,
        mode: bool = False,
        max_hands: int = 1,
        detection_con: float = 0.7,
        track_con: float = 0.7,
    ):
        self.mode = mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_con,
            min_tracking_confidence=self.track_con,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_draw_styles = mp.solutions.drawing_styles

        self.results = None
        self.tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky

    def find_hands(self, img: np.ndarray, draw: bool = True) -> np.ndarray:
        """
        Process the BGR image and optionally draw hand landmarks.
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks and draw:
            for hand_lms in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img,
                    hand_lms,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw_styles.get_default_hand_landmarks_style(),
                    self.mp_draw_styles.get_default_hand_connections_style(),
                )
        return img

    def find_positions(self, img: np.ndarray, hand_no: int = 0):
        """
        Extract coordinates of all 21 hand landmarks for the specified hand.
        Returns:
            lm_list: List of [id, cx, cy]
            bbox: (xmin, ymin, xmax, ymax) bounding box
        """
        lm_list = []
        bbox = (0, 0, 0, 0)

        if self.results and self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                my_hand = self.results.multi_hand_landmarks[hand_no]
                h, w, _ = img.shape
                x_list = []
                y_list = []

                for idx, lm in enumerate(my_hand.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    x_list.append(cx)
                    y_list.append(cy)
                    lm_list.append([idx, cx, cy])

                xmin, xmax = min(x_list), max(x_list)
                ymin, ymax = min(y_list), max(y_list)
                bbox = (xmin, ymin, xmax, ymax)

        return lm_list, bbox

    def get_hand_label(self, hand_no: int = 0) -> str:
        """
        Returns 'Right' or 'Left' label classification from MediaPipe.
        """
        if self.results and self.results.multi_handedness:
            if hand_no < len(self.results.multi_handedness):
                return self.results.multi_handedness[hand_no].classification[0].label
        return "Right"

    def get_palm_size(self, lm_list: list) -> float:
        """
        Calculates the distance between wrist (0) and middle finger MCP knuckle (9).
        Provides a distance-invariant scale factor for the user's hand size.
        """
        if not lm_list or len(lm_list) < 21:
            return 100.0
        x0, y0 = lm_list[0][1], lm_list[0][2]
        x9, y9 = lm_list[9][1], lm_list[9][2]
        return max(30.0, float(math.hypot(x9 - x0, y9 - y0)))

    def fingers_up(self, lm_list: list) -> list:
        """
        Determines which fingers are open/extended.
        Returns: [Thumb, Index, Middle, Ring, Pinky] as 1 (up) or 0 (down).
        Uses geometric invariant comparisons to work reliably across rotations.
        """
        if not lm_list or len(lm_list) < 21:
            return [0, 0, 0, 0, 0]

        fingers = []

        # --- Thumb Detection ---
        thumb_tip = np.array(lm_list[4][1:3])
        thumb_mcp = np.array(lm_list[2][1:3])
        pinky_mcp = np.array(lm_list[17][1:3])
        wrist = np.array(lm_list[0][1:3])

        dist_thumb_tip_pinky = np.linalg.norm(thumb_tip - pinky_mcp)
        dist_thumb_mcp_pinky = np.linalg.norm(thumb_mcp - pinky_mcp)
        dist_thumb_tip_wrist = np.linalg.norm(thumb_tip - wrist)
        dist_thumb_mcp_wrist = np.linalg.norm(thumb_mcp - wrist)

        # Extended if tip is farther from pinky MCP and wrist than the joint
        if (dist_thumb_tip_pinky > dist_thumb_mcp_pinky * 1.05) and (
            dist_thumb_tip_wrist > dist_thumb_mcp_wrist * 1.05
        ):
            fingers.append(1)
        else:
            fingers.append(0)

        # --- 4 Fingers: Index, Middle, Ring, Pinky ---
        # A finger is up if the tip (8, 12, 16, 20) is higher (lower Y coordinate)
        # than its PIP joint (6, 10, 14, 18), verified by distance from wrist
        for tip_id in [8, 12, 16, 20]:
            pip_id = tip_id - 2
            dip_id = tip_id - 1
            # Primary vertical check
            is_higher_than_pip = lm_list[tip_id][2] < lm_list[pip_id][2]
            is_higher_than_dip = lm_list[tip_id][2] < lm_list[dip_id][2]

            # Invariant distance from wrist
            dist_tip_wrist = np.linalg.norm(np.array(lm_list[tip_id][1:3]) - wrist)
            dist_pip_wrist = np.linalg.norm(np.array(lm_list[pip_id][1:3]) - wrist)
            is_extended_dist = dist_tip_wrist > dist_pip_wrist

            if (is_higher_than_pip and is_higher_than_dip) or (is_higher_than_pip and is_extended_dist):
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def find_distance(
        self,
        p1_id: int,
        p2_id: int,
        lm_list: list,
        img: np.ndarray = None,
        draw: bool = True,
        color: tuple = (255, 0, 255),
        radius: int = 6,
    ):
        """
        Calculates Euclidean pixel distance between two landmarks.
        Returns:
            distance (float)
            info: [x1, y1, x2, y2, cx, cy]
        """
        if not lm_list or len(lm_list) <= max(p1_id, p2_id):
            return 999.0, [0, 0, 0, 0, 0, 0]

        x1, y1 = lm_list[p1_id][1], lm_list[p1_id][2]
        x2, y2 = lm_list[p2_id][1], lm_list[p2_id][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        length = math.hypot(x2 - x1, y2 - y1)

        if draw and img is not None:
            cv2.circle(img, (x1, y1), radius, color, cv2.FILLED)
            cv2.circle(img, (x2, y2), radius, color, cv2.FILLED)
            cv2.line(img, (x1, y1), (x2, y2), color, 2)
            cv2.circle(img, (cx, cy), radius - 2, color, cv2.FILLED)

        return length, [x1, y1, x2, y2, cx, cy]
