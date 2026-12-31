"""
COLREGs roles of the own ship and the compliance of a passing side (Rules 13, 14, 15, 17, 18).
"""
from dataclasses import dataclass

import numpy as np

from .dynamics import wrap

def compliance(role, label, rel, first_turn_deg, special=False, dmin=None, D15=None):
    """Rule 18: if the target is fishing, restricted, ..., keeping clear is enough on either side.
    Rule 15: give-way ship passes astern -> compliant ("Rule 15"); passes ahead at a closest distance >= D15 -> compliant
    ("Rule 15 ahead"); passes ahead closer, or D15 = None (strict) -> not compliant ("Rule 15")."""
    if label == 0:
        return True, "opening"
    if special:
        return True, "Rule 18"
    if role == "HEADON":
        return label > 0, "Rule 14"
    if role == "CROSS_GIVEWAY":
        if not rel["ahead"]:
            return True, "Rule 15"
        if D15 is not None and dmin is not None and dmin >= D15:
            return True, "Rule 15 ahead"
        return False, "Rule 15"
    if role == "OVERTAKING":
        return True, "Rule 13"
    if role == "CROSS_STANDON" and first_turn_deg < -1:
        return False, "Rule 17(c)"
    return True, "Rule 17"


@dataclass
class Ship:
    name: str
    p: np.ndarray       # position [x, y] (m)
    course: float       # course (rad), from north, clockwise
    U: float            # speed (m/s)

    @property
    def v(self):
        return self.U * np.array([np.sin(self.course), np.cos(self.course)])


def rel_bearing_deg(p_from, course_from, p_to):
    """Relative bearing of p_to seen from p_from (degrees in [0, 360), 0 = own bow, clockwise)."""
    d = p_to - p_from
    return (np.degrees(np.arctan2(d[0], d[1]) - course_from)) % 360


def colregs_role(own: Ship, other: Ship, headon_tol=10.0, parallel_tol=22.5):
    """COLREGs role of the own ship towards one target, from the relative geometry.
        beta   = bearing of the target relative to own heading
        beta_t = bearing of the own ship relative to the target's heading
        beta_t in (112.5, 247.5)                   -> own ship is in the target's stern sector: OVERTAKING (Rule 13)
        beta   in (112.5, 247.5)                   -> target is in own stern sector: OVERTAKEN
        courses nearly opposite and target ahead   -> HEADON (Rule 14)
        courses within parallel_tol (same way)     -> the faster ship is coming up with the slower one:
                                                      own faster -> OVERTAKING, otherwise OVERTAKEN
                                                      (Rule 13(c): in doubt, a ship shall assume she is overtaking).
                                                      Two ships on nearly parallel courses are not crossing (Rule 15
                                                      needs crossing courses); without this check a ship abeam on the
                                                      starboard side, same course, was a crossing give-way case.
                                                      parallel_tol = 22.5 deg, the angle of Rule 13(a)
        beta in (0, 112.5]                         -> target on the starboard side: CROSS_GIVEWAY (Rule 15)
        otherwise                                  -> CROSS_STANDON (Rule 17)
    The checks are applied in this order."""
    beta = rel_bearing_deg(own.p, own.course, other.p)
    beta_t = rel_bearing_deg(other.p, other.course, own.p)
    dcourse = np.degrees(wrap(other.course - own.course))
    if 112.5 < beta_t < 247.5:
        return "OVERTAKING"
    if 112.5 < beta < 247.5:
        return "OVERTAKEN"
    if abs(abs(dcourse) - 180) < headon_tol and (beta < headon_tol or beta > 360 - headon_tol):
        return "HEADON"
    if abs(dcourse) < parallel_tol:
        return "OVERTAKING" if own.U > other.U else "OVERTAKEN"
    if 0 < beta <= 112.5:
        return "CROSS_GIVEWAY"
    return "CROSS_STANDON"


class Relations:
    """The type of encounter of one own ship towards every other ship over time (Rule 13 (b) and (d)).
        start   one ship is more than 22.5 deg abaft the beam of the other, is faster, approaches (predicted TCPA > 0) and is
                within start_nm n mile: the own ship is OVERTAKING if she is that ship, OVERTAKEN if the other one is
        kept    whatever the bearing does afterwards
        end     predicted TCPA = 0 and range >= end_nm n mile ('finally past and clear')
    Without a relation the type is colregs_role() of the present geometry. TCPA is read under the command in force.
    start_nm = 0: no relation is ever kept, the type is colregs_role() at every step."""

    def __init__(self, start_nm, end_nm):
        self.start, self.end, self.kept = start_nm * 1852.0, end_nm * 1852.0, {}
        self.log_none = 0.0                                  # version when_cum: log of the probability that no draw has come up so far

    def update(self, ov, tg, tcpa):
        """One step. ov = own velocity (m/s); tg = the ships of the scene (mmsi, source, relative position, velocity, status);
        tcpa = their predicted TCPA under the command in force. Returns the type towards every ship, in the order of tg."""
        own, out = Ship("own", np.zeros(2), float(np.arctan2(ov[0], ov[1])), float(np.hypot(*ov))), []
        for (m, _, p, v, _), tau in zip(tg, tcpa):
            other = Ship(str(m), np.asarray(p, float), float(np.arctan2(v[0], v[1])), float(np.hypot(*v)))
            rng = float(np.hypot(*p))
            if m in self.kept and tau <= 0 and rng >= self.end:
                del self.kept[m]
            if m not in self.kept and tau > 0 and rng <= self.start:
                if 112.5 < rel_bearing_deg(other.p, other.course, own.p) < 247.5 and own.U > other.U:
                    self.kept[m] = "OVERTAKING"
                elif 112.5 < rel_bearing_deg(own.p, own.course, other.p) < 247.5 and other.U > own.U:
                    self.kept[m] = "OVERTAKEN"
            out.append(self.kept.get(m) or colregs_role(own, other))
        return out
