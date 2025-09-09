from typing import Dict, List, Optional
import numpy as np

def _bounded_score(v: float, low: float, high: float) -> float:
    """Return 0..1 score for v within [low, high], tapering linearly outside."""
    if v is None:
        return 0.0
    if v < low:
        return max(0.0, 1.0 - (low - v) / (0.5*low + 1e-6))
    if v > high:
        return max(0.0, 1.0 - (v - high) / (0.5*high + 1e-6))
    return 1.0

def _stability_score(series: List[float]) -> float:
    arr = np.array([x for x in series if x is not None], dtype=float)
    if len(arr) < 5:
        return 0.5
    # lower std => better stability, normalize by mean magnitude
    s = float(arr.std())
    m = float(abs(arr).mean() + 1e-6)
    z = s / m
    return float(max(0.0, min(1.0, 1.0 - z)))

def _centered_score(series: List[float], target: float = 0.0, tol: float = 0.05):
    arr = np.array([x for x in series if x is not None], dtype=float)
    if len(arr) == 0:
        return 0.0
    dev = float(np.abs(arr - target).mean())
    return float(max(0.0, min(1.0, 1.0 - dev / (tol + 1e-6))))

def compute_scores(metrics: Dict[str, List[Optional[float]]], cfg: Dict) -> Dict:
    M = cfg['metrics']; S = cfg['scoring']
    elbow = metrics.get('elbow_angle', [])
    spine = metrics.get('spine_lean', [])
    headx = metrics.get('head_over_knee_x', [])
    foot  = metrics.get('foot_dir', [])

    # Helpers
    elbow_good = _bounded_score(np.nanmedian(elbow), M['elbow_angle_deg_good'][0], M['elbow_angle_deg_good'][1]) if elbow else 0.0
    spine_good = _bounded_score(np.nanmedian(spine), M['spine_lean_deg_good'][0], M['spine_lean_deg_good'][1]) if spine else 0.0
    head_good  = 1.0 - min(np.nanmean(headx), M['head_over_knee_x_norm_max']) / (M['head_over_knee_x_norm_max'] + 1e-6) if headx else 0.0
    foot_good  = _bounded_score(np.nanmedian(foot), M['foot_direction_deg_good'][0], M['foot_direction_deg_good'][1]) if foot else 0.0

    elbow_stab = _stability_score([x for x in elbow if x is not None])
    spine_stab = _stability_score([x for x in spine if x is not None])
    foot_stab  = _stability_score([x for x in foot  if x is not None])

    # Follow-through: compare last quarter to overall medians (returning to neutral, staying aligned)
    n = max(len(spine), len(headx), 1)
    last_q = slice(int(0.75*n), n)
    spine_last = [x for x in spine[last_q] if x is not None]
    head_last  = [x for x in headx[last_q] if x is not None]
    spine_recov = 1.0 - min(abs((np.nanmedian(spine_last) if len(spine_last) else np.nanmedian(spine)) - 15.0), 30.0) / 30.0
    head_recov  = 1.0 - min((np.nanmean(head_last) if len(head_last) else np.nanmean(headx)) / (M['head_over_knee_x_norm_max'] + 1e-6), 1.0)

    # Weighted category scores -> 1..10
    def to10(x): return float(round(1.0 + 9.0 * max(0.0, min(1.0, x)), 1))

    scores = {}
    scores['Footwork'] = to10(S['footwork']['foot_direction_weight'] * foot_good + S['footwork']['foot_direction_stability_weight'] * foot_stab)
    scores['Head Position'] = to10(S['head_position']['head_over_knee_weight'] * head_good)
    scores['Swing Control'] = to10(S['swing_control']['elbow_angle_goodness_weight'] * elbow_good + S['swing_control']['elbow_smoothness_weight'] * elbow_stab)
    scores['Balance'] = to10(S['balance']['spine_lean_goodness_weight'] * spine_good + S['balance']['spine_stability_weight'] * spine_stab)
    scores['Follow-through'] = to10(S['follow_through']['recovery_lean_weight'] * spine_recov + S['follow_through']['recovery_head_align_weight'] * head_recov)

    # Actionable feedback strings
    feedback = {k: [] for k in scores.keys()}
    if foot_good < 0.6: feedback['Footwork'].append('Angle your front foot between {}°–{}°; currently off-target.'.format(*M['foot_direction_deg_good']))
    if foot_stab  < 0.6: feedback['Footwork'].append('Keep foot direction steadier through stride and impact.')
    if head_good  < 0.6: feedback['Head Position'].append('Bring head closer over the front knee at impact (reduce lateral gap).')
    if elbow_good < 0.6: feedback['Swing Control'].append('Maintain front elbow elevation around {}°–{}° during swing.'.format(*M['elbow_angle_deg_good']))
    if elbow_stab < 0.6: feedback['Swing Control'].append('Smooth out abrupt elbow angle changes.')
    if spine_good < 0.6: feedback['Balance'].append('Keep spine lean in the {}°–{}° range for better balance.'.format(*M['spine_lean_deg_good']))
    if spine_stab < 0.6: feedback['Balance'].append('Reduce torso swaying; hold your shape through the drive.')
    if spine_recov < 0.6 or head_recov < 0.6:
        feedback['Follow-through'].append('Recover to a stable, upright finish with head staying aligned.')

    # Guarantee at least one line of feedback
    for k in feedback:
        if not feedback[k]:
            feedback[k].append('Looks solid. Keep practicing this rhythm.')

    return {
        'scores': scores,
        'feedback': feedback
    }
