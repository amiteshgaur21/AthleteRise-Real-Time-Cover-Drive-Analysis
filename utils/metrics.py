from typing import Dict, Optional, Tuple
from .geometry import angle_at_point, angle_vs_vertical, angle_vs_horizontal

def pick_front(side: str, left_val, right_val):
    """For right-handed batter, front is LEFT side. For left-handed, front is RIGHT."""
    if side.lower().startswith('r'):
        return left_val
    return right_val

def front_elbow_angle(kpts: Dict[str, Tuple[float, float]], handed: str) -> Optional[float]:
    shoulder = pick_front(handed, kpts.get('l_shoulder'), kpts.get('r_shoulder'))
    elbow    = pick_front(handed, kpts.get('l_elbow'),    kpts.get('r_elbow'))
    wrist    = pick_front(handed, kpts.get('l_wrist'),    kpts.get('r_wrist'))
    if shoulder and elbow and wrist:
        return angle_at_point(shoulder, elbow, wrist)
    return None

def spine_lean_deg(kpts: Dict[str, Tuple[float, float]]) -> Optional[float]:
    l_sh = kpts.get('l_shoulder'); r_sh = kpts.get('r_shoulder')
    l_hp = kpts.get('l_hip');      r_hp = kpts.get('r_hip')
    if l_sh and r_sh and l_hp and r_hp:
        sh_mid = ((l_sh[0]+r_sh[0])/2.0, (l_sh[1]+r_sh[1])/2.0)
        hp_mid = ((l_hp[0]+r_hp[0])/2.0, (l_hp[1]+r_hp[1])/2.0)
        return angle_vs_vertical(hp_mid, sh_mid)
    return None

def head_over_knee_xnorm(kpts: Dict[str, Tuple[float, float]], handed: str, frame_w: int) -> Optional[float]:
    head = kpts.get('nose')
    knee = pick_front(handed, kpts.get('l_knee'), kpts.get('r_knee'))
    if head and knee:
        return abs(head[0] - knee[0]) / max(frame_w, 1)
    return None

def front_foot_direction_deg(kpts: Dict[str, Tuple[float, float]], handed: str) -> Optional[float]:
    ankle = pick_front(handed, kpts.get('l_ankle'), kpts.get('r_ankle'))
    toe   = pick_front(handed, kpts.get('l_foot_index'), kpts.get('r_foot_index'))
    if ankle and toe:
        return angle_vs_horizontal(ankle, toe)
    return None
