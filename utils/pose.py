from dataclasses import dataclass
from typing import Dict, Tuple, Optional

@dataclass
class Landmark2D:
    x: float
    y: float
    visibility: float = 1.0

def mp_to_pixels(landmark, w: int, h: int) -> Landmark2D:
    return Landmark2D(x=landmark.x * w, y=landmark.y * h, visibility=getattr(landmark, 'visibility', 1.0))

def extract_keypoints(results, w: int, h: int, min_vis: float = 0.5) -> Dict[str, Optional[Tuple[float, float]]]:
    """Extracts a subset of landmarks into a simple dict of (x,y) or None if missing/low visibility."""
    try:
        lm = results.pose_landmarks.landmark  # type: ignore
    except Exception:
        return {
            'nose': None, 'l_shoulder': None, 'r_shoulder': None, 'l_elbow': None, 'r_elbow': None,
            'l_wrist': None, 'r_wrist': None, 'l_hip': None, 'r_hip': None,
            'l_knee': None, 'r_knee': None, 'l_ankle': None, 'r_ankle': None,
            'l_foot_index': None, 'r_foot_index': None
        }

    import mediapipe as mp
    P = mp.solutions.pose.PoseLandmark

    def get(p):
        L = lm[p.value]
        if getattr(L, 'visibility', 1.0) < min_vis:
            return None
        return (L.x * w, L.y * h)

    return {
        'nose': get(P.NOSE),
        'l_shoulder': get(P.LEFT_SHOULDER),
        'r_shoulder': get(P.RIGHT_SHOULDER),
        'l_elbow': get(P.LEFT_ELBOW),
        'r_elbow': get(P.RIGHT_ELBOW),
        'l_wrist': get(P.LEFT_WRIST),
        'r_wrist': get(P.RIGHT_WRIST),
        'l_hip': get(P.LEFT_HIP),
        'r_hip': get(P.RIGHT_HIP),
        'l_knee': get(P.LEFT_KNEE),
        'r_knee': get(P.RIGHT_KNEE),
        'l_ankle': get(P.LEFT_ANKLE),
        'r_ankle': get(P.RIGHT_ANKLE),
        'l_foot_index': get(P.LEFT_FOOT_INDEX),
        'r_foot_index': get(P.RIGHT_FOOT_INDEX),
    }
