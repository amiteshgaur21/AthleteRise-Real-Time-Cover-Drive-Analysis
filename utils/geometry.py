import math
from typing import Tuple, Optional

Point = Tuple[float, float]

def _safe_vec(a: Point, b: Point):
    return (a[0]-b[0], a[1]-b[1])

def _norm(v):
    return math.hypot(v[0], v[1]) + 1e-6

def angle_at_point(a: Point, b: Point, c: Point) -> Optional[float]:
    """Return angle ABC (at b) in degrees, or None if invalid."""
    try:
        ba = _safe_vec(a, b)
        bc = _safe_vec(c, b)
        cosang = (ba[0]*bc[0] + ba[1]*bc[1]) / (_norm(ba)*_norm(bc))
        cosang = max(min(cosang, 1.0), -1.0)
        ang = math.degrees(math.acos(cosang))
        return ang
    except Exception:
        return None

def angle_vs_horizontal(p1: Point, p2: Point) -> Optional[float]:
    """Angle of vector p1->p2 vs image x-axis (degrees, 0..180)."""
    try:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        ang = abs(math.degrees(math.atan2(dy, dx)))
        return ang
    except Exception:
        return None

def angle_vs_vertical(p1: Point, p2: Point) -> Optional[float]:
    """Angle between vector p1->p2 and the UPWARDS vertical axis (degrees).
    Image y grows downwards; upwards vertical is (0,-1)."""
    try:
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        # vector to vertical up (0,-1)
        dot = dx*0 + dy*(-1)
        mag = _norm((dx, dy))*1.0
        cosang = dot / (mag if mag != 0 else 1e-6)
        cosang = max(min(cosang, 1.0), -1.0)
        ang = math.degrees(math.acos(cosang))
        return ang
    except Exception:
        return None
