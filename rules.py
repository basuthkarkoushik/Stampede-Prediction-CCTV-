"""
rules.py - the fixed LOW / MEDIUM / HIGH rules and the suggested staff actions.
(Moved here from crowd_system.py so that every part of the project shares one copy.
 crowd_system.py still exports the same names, so older imports keep working.)

These are fixed rules, not learned.
"""
HOLD_SECONDS = 3.0          # keep a HIGH alert at least this long (events can be under a second)
WATCH_AT = 0.40             # average panic score from which the crowd is called "restless"
CROWDED = 0.8               # capacity used from which a panic is a stampede danger
FULL = 1.0                  # capacity used from which the area is overcrowded

COLORS = {"LOW": (0, 150, 0), "MEDIUM": (0, 140, 255), "HIGH": (0, 0, 220),
          "UNKNOWN": (110, 110, 110)}   # BGR

UNKNOWN_ACTIONS = ["Check the camera and its network link",
                   "Do not assume the area is safe: send someone to look",
                   "Risk is shown again when the picture is back"]


def decide(alert, risk, density):
    """-> (level, title, [actions])   (same rules as before)"""
    if alert:
        if density >= CROWDED:
            return "HIGH", "STAMPEDE DANGER", ["Stop entry at all gates",
                                               "Open all exits, guide people to wide routes",
                                               "Call security and medical team"]
        return "HIGH", "PANIC DETECTED", ["Send staff to this area now",
                                          "Find the cause (fight, fire, loud noise)",
                                          "Keep all exits clear"]
    if density >= FULL:
        return "MEDIUM", "OVERCROWDED", ["Pause new entries",
                                         "Open extra exits, make a one-way flow",
                                         "Send staff to the densest spot"]
    if risk >= WATCH_AT:
        return "MEDIUM", "RESTLESS CROWD", ["Watch this area closely",
                                            "Keep staff ready near the exits"]
    return "LOW", "NORMAL", ["No action needed", "Keep monitoring"]
