from typing import Dict, Tuple, Optional, List
import cv2
import mediapipe as mp

def draw_pose(frame, results):
    mp.solutions.drawing_utils.draw_landmarks(
        image=frame,
        landmark_list=results.pose_landmarks,
        connections=mp.solutions.pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style()
    )

def put_texts(frame, lines: List[str], org=(10, 24)):
    x, y = org
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (x, y + i*26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 2, cv2.LINE_AA)
        cv2.putText(frame, text, (x, y + i*26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 1, cv2.LINE_AA)

def cue_text(value_ok: bool, ok_msg: str, bad_msg: str) -> str:
    return ("✅ " + ok_msg) if value_ok else ("❌ " + bad_msg)
