"""The post-draft game plan: what one player should do as their own brawler.

At most five short lines, each answering a different question: where to start, what distance to
fight at, who to watch for, how to use the Super, and how to close the mode out. Every line is a
rule over reviewed facts (kit reach and Super, map cover, opening slot, class), so it costs
nothing to serve and a missing fact drops its line instead of guessing. No line quotes a win rate:
the match data records drafts and results, not how anyone played.

Pure stdlib: this runs on the serve path.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

from bsdraft.constants import TEAM_SIZE
from bsdraft.data import reference as R
from bsdraft.engine import positioning, tactics
from bsdraft.engine.brawler_kits import KITS, Kit
from bsdraft.engine.gadget_maps import map_traits

GOAL = {
    "Gem Grab": "Hold 10 gems until the countdown ends.",
    "Brawl Ball": "Score two goals, or be ahead when time runs out.",
    "Knockout": "Win two rounds. Nobody respawns within a round.",
    "Heist": "Break their safe before they break yours.",
    "Hot Zone": "Stand in the zone longer than they do.",
    "Bounty": "Have more stars when time runs out.",
}

# Opening line per slot in :mod:`positioning`. {a}/{b} are your teammates in the other two
# slots, in the order listed in _MATES.
_START = {
    ("Gem Grab", "mine"): "Play the middle and pick up the gems. Once you hold most of them, step back behind {a} and {b}.",
    ("Gem Grab", "pressure_lane"): "Take a side and win it. Then attack whoever is at the mine from there.",
    ("Gem Grab", "cover_lane"): "Take a side and stay close to {a}, who picks up the gems.",
    ("Brawl Ball", "ball_lane"): "Go for the ball first. If someone blocks you, pass instead of forcing it.",
    ("Brawl Ball", "scoring_angle"): "Take a side and get ahead of the ball, so {a} can pass to you near their goal.",
    ("Brawl Ball", "last_defender"): "Stay behind the ball and guard your goal. Move up only after an enemy goes down.",
    ("Knockout", "safe_sightline"): "Hold a lane with cover behind you. Staying alive matters more than an early kill.",
    ("Knockout", "crossfire"): "Take a different lane from {a}, so nobody can hide from both of you.",
    ("Knockout", "trade"): "Play between {a} and {b}. When an enemy goes in on one of them, hit that enemy at once.",
    ("Heist", "safe_defense"): "Take the lane closest to your safe. Deal with the first attacker before you go forward.",
    ("Heist", "damage_lane"): "Push your lane and hit their safe whenever it is open. The safe matters more than kills.",
    ("Heist", "flex"): "Start in the middle and help {a} win a lane. Get back before anyone reaches your safe.",
    ("Hot Zone", "zone_anchor"): "Get on the zone early and stay alive on it.",
    ("Hot Zone", "off_angle"): "Come at the zone from another side than {a}, so enemies can't face you both.",
    ("Hot Zone", "flex"): "Stay close to {a}. Step onto the zone when they have to back off.",
    ("Bounty", "center_control"): "Hold the middle, so enemies can't get behind {a} or {b}.",
    ("Bounty", "safe_lane"): "Take the longest lane and trade from far away. With many stars on you, play behind your team.",
    ("Bounty", "pressure_angle"): "Take the other side from {a}, so cover can't hide them from both of you. Don't chase past your team.",
}
# The long lane is for shooting. Throwers and short-range brawlers who end up there play it differently.
_THROWER_SAFE_LANE = "Take the lane with the best wall to shoot over. With many stars on you, play behind your team."
_SHORT_SAFE_LANE = "Take a side and stay near cover. With many stars on you, play behind your team."
# Parallel Plays is the one map with exact directions (positioning._MAP_SLOTS).
_START_ON_MAP = {
    (15000293, "home_zone"): "Go to the near zone at the bottom left and hold its entrance. Staying alive there matters more than chasing.",
    (15000293, "away_zone"): "Take the right side to the far zone at the top right. Fight from its near edge and fall back through the middle.",
    (15000293, "flex"): "Set up behind the middle fence and help at the far zone. Go back to the near one only if {a} goes down.",
}
_MATES = {
    "mine": ("pressure_lane", "cover_lane"), "cover_lane": ("mine",), "scoring_angle": ("ball_lane",),
    "crossfire": ("safe_sightline",), "trade": ("safe_sightline", "crossfire"),
    "off_angle": ("zone_anchor",), "center_control": ("safe_lane", "pressure_angle"),
    "pressure_angle": ("safe_lane",),
}
_FLEX_MATE = {"Heist": "damage_lane", "Hot Zone": "zone_anchor"}

_CLOSE = {
    "Gem Grab": "At 10 gems, stop chasing. Stay between the enemy and {carrier} until the countdown ends.",
    "Brawl Ball": "After you win a fight, go for the goal right away, before they respawn.",
    "Knockout": "After the first kill, close in together. Don't chase alone.",
    "Heist": "After you win a fight, hit the safe instead of chasing.",
    "Hot Zone": "Don't leave the zone to chase. Back off only when you need to heal.",
    "Bounty": "With a star lead late, back off and stay alive. They have to come to you.",
}
_CLOSE_SLOT = {
    ("Gem Grab", "mine"): "At 10 gems, stop fighting. Head home and keep your team in front of you.",
    ("Brawl Ball", "last_defender"): "After you win a fight, move up and help score. With a late lead, stay home.",
    ("Heist", "safe_defense"): "If someone slips past you, go back first. An open safe loses games fast.",
}

# What to do with a Super of each kind. A mode entry wins over "".
_USE = {
    "dive": {"": "Go in after a teammate has landed damage, not first.",
             "Gem Grab": "Use it on whoever holds the gems, once they are hurt.",
             "Brawl Ball": "Use it on the last defender while a teammate has the ball.",
             "Knockout": "Hold it until someone is hurt or out of ammo.",
             "Heist": "Use it to reach their safe while they are busy.",
             "Hot Zone": "Use it on someone who is standing in the zone.",
             "Bounty": "Use it on a hurt target you can finish, then get out."},
    "escape": {"": "Keep it to get out alive."},
    "push": {"": "Save it for the first enemy who gets on top of you or a teammate.",
             "Brawl Ball": "Save it to stop a goal, or to clear the way to theirs.",
             "Heist": "Save it to get attackers off your safe.",
             "Hot Zone": "Use it to clear the zone."},
    "breach": {"": "Open the wall they hide behind, then shoot through the gap.",
               "Brawl Ball": "Open the walls in front of their goal.",
               "Heist": "Open a straight line to their safe."},
    "zone": {"": "Use it to cut off a hurt enemy's way out.",
             "Gem Grab": "Put it on the mine when they step in for gems.",
             "Brawl Ball": "Put it in front of your goal when they attack.",
             "Heist": "Put it on the path they take to your safe.",
             "Hot Zone": "Put it on the zone when they step in."},
    "heal": {"": "Use it during a fight while teammates are hurt, not after someone goes down."},
    "station": {"": "Place it where your team fights but they can't easily shoot it.",
                "Hot Zone": "Place it next to the zone, where they can't easily shoot it.",
                "Gem Grab": "Place it near the mine, where they can't easily shoot it."},
    "pet": {"": "Send it in first, so they spend ammo on it, then attack."},
    "burst": {"": "Use it to finish someone who is already hurt.",
              "Heist": "Use it on their safe when you have a clear shot."},
    "finish": {"": "Use it to finish someone who is already hurt."},
    "aura": {"": "Use it when enemies are right next to you."},
    "shield": {"": "Turn it on as you walk in, before you take damage."},
    "stealth": {"": "Use it to reach someone who is alone, or to get out alive."},
    "veil": {"": "Use it to walk your team in together."},
    "pull": {"": "Use it when your teammates are close enough to shoot the target."},
    "stop": {"": "Save it for their most dangerous player, then attack together."},
    "mark": {"": "Hit a target your whole team can shoot."},
    "buff": {"": "Use it as your team goes in, or to get everyone out."},
    "form": {"": "Start it just before a fight, not halfway through."},
    "block": {"": "Use it to close off a path or to protect your own spot.",
              "Brawl Ball": "Use it to block the way to your goal."},
}
# Throwers don't need a gap in the wall, and lose their own cover by making one.
_LOBBED_BREACH = {"": "Use it on someone behind cover, or to knock back whoever gets close.",
                  "Heist": "Use it on their safe, or to knock attackers away from yours."}
_SELF_DEFENSE = {"escape", "push", "stop"}
_TOO_SLOW_FOR_DIVERS = {"Frank", "Willow"}   # a long windup; a Super that heals its target
_NEEDS_A_BRAWLER = {"Lily"}                  # the Super only connects with players, never the safe

# How tactics.CARRIERS use their Super while they hold the gems or the ball.
_CARRIER_USE = {
    "Janet": "Keep it to fly home when you hold the gems.",
    "Gus": "Keep the shield for the walk home with the gems.",
    "Gray": "Aim it toward home when you hold the gems.",
    "Pam": "Place it where you can retreat to it after picking up gems.",
    "Melodie": "Kick the ball ahead, then dash to it.",
    "Max": "Use it to run the ball in, or right after you pass it ahead.",
    "Darryl": "Pass the ball ahead first, then roll through the defender.",
}

# Opponents whose base kit gets onto a ranged player. The line replaces "<name>'s Super ...".
_REACHES_YOU = {
    "Edgar": "Edgar jumps over walls onto a target.",
    "Mortis": "Mortis dashes in with every attack.",
    "Leon": "Leon goes invisible to get close.",
    "Alli": "Alli goes invisible to get close.",
    "Bolt": "Bolt rolls straight at you.",
    "Stu": "Stu dashes in and out.",
}
# Opponents whose own advice replaces the usual one, for everybody or only for ranged brawlers.
_SPECIAL_THREAT = {
    "Kenji": "Kenji dashes in to attack. After their Super they reappear where they started, so shoot there.",
    "Ollie": "Ollie dashes in, then pulls you closer and stops you from attacking. Get away before it goes off.",
}
_SPECIAL_FROM_RANGE = {
    "Buzz": "Buzz's Super stuns you and anyone right beside you. Shoot before they land, and keep a few tiles from teammates.",
    "Cordelius": "Cordelius' Super takes you away for a one-on-one, even through walls. Keep your distance when it is ready.",
    "Fang": "Fang's Super hits one of you, then bounces to anyone nearby. Keep ammo ready and spread out.",
    "Frank": "Frank's Super breaks walls and stuns everyone it hits. Walk out of reach while they wind up.",
}
_HITS_NEIGHBORS = {"Buzz", "Fang"}
# Close-range brawlers with one Super that still reaches a thrower.
_ALSO_FROM_FAR = {
    "Bibi": "Bibi swings up close, but their bubble can reach you from far away. Back up while you shoot.",
    "Sam": "Sam can throw their Super at you from far away. Sidestep it, then back up while you shoot.",
}
_PLURAL = {"Larry & Lawrie", "Thunder Frogs"}
_HOOKS_FROM_FAR = {"Nori"}   # the held attack reaches far past the normal swing
_CLOSE_DAMAGE = {"Bull", "Griff", "Shelly", "Spike"}   # pellets or coins that all land up close
_FIGHTS_CLOSE = {"Leon", "Shelly"}   # long reach, but most of the damage is lost over distance
_FRONT = {"Tank", "Assassin"}
_REACH_GAP = 1.5   # tiles. Smaller gaps don't change how a lane is played.
_SHORT_REACH = 5.8
_LONG_LANE_REACH = 7   # less than this can't trade shots down the longest lane
_SHORT_TANK_REACH = 6.5   # Darryl and Frank can shoot further than they want to fight


def _join(names: Sequence[str]) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _verb(names: Sequence[str], one: str, many: str) -> str:
    return many if len(names) > 1 or names[0] in _PLURAL else one


def _own(name: str) -> str:
    return name + ("'" if name.endswith("s") else "'s")


def _does(kit: Kit, reader: bool) -> str:
    words = (dict(self="you", they="you", their="your", foe="one enemy", foes="enemies") if reader else
             dict(self="them", they="they", their="their", foe="you", foes="you"))
    return kit.does.format(**words)


def _is_short(b: R.Brawler) -> bool:
    kit = KITS.get(b.name)
    if kit is None:
        return b.cls in _FRONT
    return kit.reach < (_SHORT_TANK_REACH if b.cls == "Tank" else _SHORT_REACH)


def _start_line(me, kit, slot, mode, map_id, slots) -> Optional[str]:
    if slot is None:
        return None
    if "home_zone" in slots:
        return _START_ON_MAP[map_id, slot].format(a=slots["home_zone"])
    if slot == "safe_lane":
        if not _is_short(me) and kit and kit.lobs:
            return _THROWER_SAFE_LANE
        if _is_short(me) or (kit and kit.reach < _LONG_LANE_REACH):
            return _SHORT_SAFE_LANE
    mates = (_FLEX_MATE[mode],) if slot == "flex" else _MATES.get(slot, ())
    return _START[mode, slot].format(**dict(zip("ab", (slots[m] for m in mates))))


def _range_line(me, kit, mode, traits, foes) -> str:
    if kit.fight:
        return kit.fight
    walls, bushes = "walls" in traits, "bushy" in traits
    if kit.lobs and not _is_short(me):
        few = "sparse_cover" in traits or ("open" in traits and not walls)
        return ("This map has few walls to hide behind. Pick your spot early and don't get caught away from it."
                if few else "Stay behind a wall and shoot over it. Move when they find an angle on you.")
    if _is_short(me):
        if walls or bushes:
            way = "from wall to wall and through bushes" if walls and bushes else (
                "from wall to wall" if walls else "through the bushes")
            return f"You have to get close. Move {way}, not down an open lane."
        return "You have to get close. Go in right after they shoot, not before."
    if me.name in _FIGHTS_CLOSE:
        return "You hit hardest up close. " + (
            "Wait in a bush or behind a corner and let them come to you." if walls and bushes else
            "Wait behind a corner and let them come to you." if walls else
            "Wait in a bush and let them come to you." if bushes else
            "Go in right after they shoot, not before.")
    back_up = "Shoot them before they reach the zone." if mode == "Hot Zone" else "Shoot from far away and back up when they walk in."
    # Cover doesn't help against throwers, so they never count as outranging you; _threat covers them.
    known = [(e.name, KITS[e.name]) for e in foes if e.name in KITS and e.name not in _HOOKS_FROM_FAR]
    longer = [n for n, k in known if k.reach >= kit.reach + _REACH_GAP and not k.lobs]
    shorter = [n for n, k in known if k.reach <= kit.reach - _REACH_GAP]
    if longer:
        line = f"{_join(longer)} {_verb(longer, 'outranges', 'outrange')} you, so keep cover close."
        return line + (f" Shoot {_join(shorter)} from as far away as you can." if shorter else
                       " Step out to shoot, then step back.")
    if shorter:
        who = "all three of them" if len(shorter) == TEAM_SIZE else _join(shorter)
        return f"You outrange {who}. {back_up}"
    if any(not k.lobs for _, k in known):
        return "Your range is about the same as theirs. Shoot from cover, then step back to heal."
    if kit.reach >= 9:
        return f"You have long range. {back_up}"
    return "You have medium range. Shoot from cover and don't walk down an open lane."


def _threat(me, kit, foe, walls) -> tuple:
    """``(weight, group, line)`` for one opponent. The response depends on how you fight."""
    fk = KITS.get(foe.name)
    if fk is None:
        return 0, "", ""
    act = f"{_own(foe.name)} Super {_does(fk, reader=False)}."
    if foe.name in _SPECIAL_THREAT:
        return 5, "", _SPECIAL_THREAT[foe.name]
    throws = f"{foe.name} {_verb([foe.name], 'hits', 'hit')} behind walls"
    if _is_short(me):
        if fk.kind in ("push", "stop"):
            return 5, "stop", f"{act} Make them use it before you go all in."
        if foe.name == "Colette" and me.cls == "Tank":
            return 4.5, "", "Colette's hits take a share of your health, so being tanky doesn't help. Bring a teammate."
        if foe.name in _CLOSE_DAMAGE:
            return 4, "close", f"{foe.name} hits hardest up close. Wait until they have spent ammo before you walk in."
        if fk.kind == "dive" or foe.name in _REACHES_YOU:
            return 3, "dive", f"{_REACHES_YOU.get(foe.name, act)} If they go for a teammate, turn around and hit them."
        if fk.lobs:
            return 2.5, "lob", f"{throws}. Get close to them when the way is clear."
        return 0, "", ""
    act = _SPECIAL_FROM_RANGE.get(foe.name, act)
    if tactics.has_dive_profile(foe.name):
        return 6, "dive", _REACHES_YOU.get(foe.name, act)
    if foe.name in _REACHES_YOU or fk.kind == "dive":
        return 5, "dive", _REACHES_YOU.get(foe.name, act)
    if fk.kind == "breach" and walls and (kit.lobs or me.name == "Rico"):
        return 4.5, "", f"{act} Have a second wall to move to."
    if fk.kind == "pull":
        return 4, "", f"{act} Step back when it is ready."
    if fk.lobs:
        return 3.5, "lob", f"{throws}. Keep moving, because cover won't protect you."
    if foe.name in _ALSO_FROM_FAR and kit.lobs:
        return 3, "", _ALSO_FROM_FAR[foe.name]
    if _is_short(foe) and kit.lobs:   # everyone else reads this in the range line
        return 3, "walk", f"{foe.name} has to get close to hurt you. Back up while you shoot."
    if fk.kind == "stop":
        return 2, "stop", act if foe.name in _SPECIAL_FROM_RANGE else f"{act} Don't stand in the open when it is ready."
    return 0, "", ""


def _threat_line(me, kit, foes, traits, guard) -> tuple:
    """``(names, line)`` for the one or two opponents that change how you play most."""
    ranked = sorted(((*_threat(me, kit, f, "walls" in traits), f.name) for f in foes), key=lambda t: (-t[0], t[3]))
    if not ranked or ranked[0][0] <= 0:
        return [], ""
    weight, group, line, name = ranked[0]
    names = [name] + [t[3] for t in ranked[1:2] if group and t[1] == group and t[0] >= 3]
    ranged = not _is_short(me)
    if group == "dive" and ranged:
        near = guard if guard and guard != me.name else "a teammate"
        if len(names) == 2:
            line = f"{_join(names)} will both try to get on top of you."
        if len(names) == 1 and name in _SPECIAL_FROM_RANGE:
            pass
        elif _HITS_NEIGHBORS & set(names):
            line += " Keep ammo ready, and keep a few tiles between you and your teammates."
        elif me.name in _FIGHTS_CLOSE:
            line += " Keep your ammo, let them come, and hit them up close."
        else:
            line += f" Keep ammo ready for when they reach you, and stay near {near}."
    elif len(names) == 2:
        line = {
            "stop": f"{_join(names)} can both stop you as you go in. Make them use their Supers first.",
            "close": f"{_join(names)} hit hardest up close. Wait until they have spent ammo before you walk in.",
            "dive": f"{_join(names)} will go for your teammates. Turn around and hit them when they do.",
            "lob": f"{_join(names)} hit behind walls. " + (
                "Keep moving, because cover won't protect you." if ranged else "Get close to them when the way is clear."),
            "walk": f"{_join(names)} have to get close to hurt you. Back up while you shoot.",
        }[group]
    return names, line


def _super_line(me, kit, mode, slot, mates, traits, divers, guarding) -> str:
    does = f"It {_does(kit, reader=True)}."
    if guarding:
        return f"{does} Save it for when {_join(divers)} {_verb(divers, 'goes', 'go')} in on {' or '.join(guarding)}."
    if slot in ("mine", "ball_lane") and me.name in _CARRIER_USE and me.name in tactics.CARRIERS.get(mode, ()):
        return f"{does} {_CARRIER_USE[me.name]}"
    if divers and kit.kind in _SELF_DEFENSE and me.name not in _TOO_SLOW_FOR_DIVERS:
        return f"{does} Save it for {_join(divers)}."
    own = kit.use if isinstance(kit.use, dict) else {"": kit.use}
    use = own.get(mode) or own.get("") or _USE[kit.kind].get(mode) or _USE[kit.kind][""]
    if mode == "Heist" and me.name in _NEEDS_A_BRAWLER:
        use = _USE[kit.kind][""]
    if kit.kind == "breach":
        needs_walls = [m.name for m in mates if m.name == "Rico" or (m.name in KITS and KITS[m.name].lobs)]
        if kit.lobs and mode != "Brawl Ball":
            use = _LOBBED_BREACH.get(mode, _LOBBED_BREACH[""])
        elif "sparse_cover" in traits and mode not in ("Brawl Ball", "Heist"):
            use = "There are few walls worth breaking here, so use it for damage."
        elif needs_walls:
            use += f" Leave the walls {_join(needs_walls)} {_verb(needs_walls, 'needs', 'need')}."
        if kit.lobs:
            use += " Leave your own wall standing."
    return f"{does} {use}"


def brawler_plan(brawler_id: int, mode: str, map_id: Optional[int] = None,
                 allies: Optional[List[int]] = None, enemies: Optional[List[int]] = None) -> Optional[dict]:
    """The plan for ``brawler_id``, or ``None`` for an unknown brawler or mode.

    ``allies`` may include the brawler itself. Without a full team there is no opening slot, and
    without enemies (blind pick) there is no opponent line and the range line describes your own kit.
    """
    byid = {b.id: b for b in R.load_brawlers()}
    me = byid.get(brawler_id)
    if me is None or mode not in GOAL:
        return None
    mates = [byid[i] for i in dict.fromkeys(allies or []) if i in byid and i != brawler_id][:TEAM_SIZE - 1]
    taken = {brawler_id, *(m.id for m in mates)}
    foes = [byid[i] for i in dict.fromkeys(enemies or []) if i in byid and i not in taken][:TEAM_SIZE]
    traits, kit = map_traits(map_id, mode), KITS.get(me.name)

    def row(b):
        return {"id": b.id, "name": b.name, "cls": b.cls}

    team, them = [row(b) for b in (me, *mates)], [row(b) for b in foes]
    defense = tactics.dive_defense(mode, team, them)
    guard = defense["name"] if defense else None
    slots = positioning.opening_slots(map_id, mode, team, guard)
    slot = next((s for s, name in slots.items() if name == me.name), None)

    lines = []

    def add(label: str, text: Optional[str]) -> None:
        if text:
            lines.append({"label": label, "text": text.replace("'", "’")})

    add("Start", _start_line(me, kit, slot, mode, map_id, slots))
    if kit:
        add("Range", _range_line(me, kit, mode, traits, foes))
        names, threat = _threat_line(me, kit, foes, traits, guard)
        add("Watch out", threat)
        divers = [n for n in names if n in {f.name for f in foes if tactics.has_dive_profile(f.name)}]
        guarding = defense["protects"] if guard == me.name else []
        add("Super", _super_line(me, kit, mode, slot, mates, traits,
                                 defense["enemies"] if guarding else divers, guarding))
    carrier = slots.get("mine", "whoever holds the gems")
    add("To win", _CLOSE_SLOT.get((mode, slot)) or _CLOSE[mode].format(carrier=carrier))
    return {"brawler_id": me.id, "brawler_name": me.name, "mode": mode, "goal": GOAL[mode], "lines": lines}
