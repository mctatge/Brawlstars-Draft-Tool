"""Rule-based jobs for the picks on the board. Covers base kits, not assumed loadouts.

Names in these small tables are catalog names. A missing profile gives no mechanic claim.
A possible reply is an example of a legal pick that would change a job, not a pick forecast.
"""
from __future__ import annotations

from bsdraft.constants import RANKED_MODES, TEAM_SIZE
from bsdraft.data import reference

# Role-specific reasons double as the slot-assignment preference. An escape is particularly
# valuable to the one player holding the gems; the ball can instead be passed ahead of a dash.
CARRIER_TOOLS = {
    "Gem Grab": {
        "Janet": "Take gems while the lanes hold. Keep your Super ready to fly out of a dive and land behind your team.",
        "Gus": "Hold mid with ranged shots. Save Spooky's shield for the retreat when you have the gems.",
        "Gene": "Check the mine approach with split shots. Keep the gems behind your lanes and look for a pull from there.",
        "Pam": "Place the healing turret where you can retreat to it after a pickup. Keep your lanes between the gems and the enemy.",
        "Gray": "Set a portal back to safety before you walk up to collect the next gem.",
    },
    "Brawl Ball": {
        "Melodie": "Kick the ball into a free lane, then use a Super dash to reach the next touch.",
        "Max": "Use the team speed boost to carry into the open lane or put the ball ahead of a teammate.",
        "Darryl": "Pass into space before rolling through the defender. Take the return pass once the lane opens.",
    },
}
CARRIER_SLOTS = {"Gem Grab": ("mine", "Gem carrier"), "Brawl Ball": ("ball_lane", "Ball carrier")}

# These tools can interrupt a diver AFTER commitment. No gadget, Star Power, or Hypercharge
# is required. Where two tools are available, prefer a ranged displacement or isolation.
_PEEL = {
    "Gale": "Keep a clear angle from the side. Save your Super to blow the diver away from the teammate they reach.",
    "Cordelius": "Stay in Super range of the backline. When the diver commits, take them into the Shadow Realm so your teammates can reposition. Until it charges, cover the landing together.",
    "Otis": "Hold your Super for the enemy who gets in. Landing the silence gives the threatened teammate time to move out.",
    "Charlie": "Save your cocoon for the diver as they reach a teammate. Cover the cocoon while your teammate moves away.",
    "Maisie": "Play within shockwave range of the threatened teammate. Start your Super as the enemy commits so the knockback creates space.",
    "Shelly": "Cover the approach with a loaded shotgun. Hold your Super to knock the diver off the teammate they reach.",
    "Lou": "Save your icy Super for the diver's route through your backline. Land main attacks to build Freeze and keep trading from separate angles until the stun triggers.",
}

# Each trigger and spacing change describes a different movement or attack mechanic. Use
# these for threats with a known access tool, including Darryl, whose catalog class is Tank.
_DIVE = {
    "Mortis": ("Can dash through the backline and heal if his bats hit multiple teammates.",
               "Give {target} a separate retreat line so Mortis cannot hit two teammates with one Super."),
    "Buzz": ("A grapple can stun teammates who stand together at the point of impact.",
             "Cover {target} from outside the landing area so one stun leaves someone free to shoot."),
    "Edgar": ("Can jump over cover directly onto a teammate.",
              "Keep a second firing angle on {target} so a teammate can hit Edgar when he lands."),
    "Darryl": ("Can roll through the front to reach a teammate behind it.",
               "Leave {target} a sideways exit and cover the end of the roll."),
    "Fang": ("Can chain a Super between nearby teammates.",
             "Leave a gap on the way to {target}, and shoot from a separate angle if Fang goes in."),
    "Lily": ("Can teleport to a teammate hit by her Super.",
             "Watch the angle into {target} and hold a shot for where Lily reappears."),
    "Melodie": ("Can use successive Super dashes to reach and follow a retreating teammate.",
                "Cover {target}'s exit from the side. Save an interrupt for the follow-up dash."),
    "Gigi": ("Can teleport past cover, spin at close range, then return to where she started.",
             "Move {target} clear of the incoming teleport. Cover the arrival from a second angle and watch for the return."),
}
_BACKLINE = {"Artillery", "Marksman", "Controller", "Support"}


def has_dive_profile(name: str) -> bool:
    """The base kit has a documented backline engage and an answer in the tactics guide."""
    return name in _DIVE


def _backline(allies):
    return [a for a in sorted(allies, key=lambda a: a["id"])
            if a["cls"] in _BACKLINE or a["name"] in ("Rico", "Colt")]


def dive_defense(mode, allies, enemies):
    if mode not in RANKED_MODES:
        return None
    divers = sorted(e["name"] for e in enemies if has_dive_profile(e["name"]))
    if not divers:
        return None
    by_name = {a["name"]: a for a in allies}
    backline = _backline(allies)
    for name, action in _PEEL.items():
        protected = [a["name"] for a in backline if a["name"] != name]
        if name in by_name and protected:
            return {"name": name, "protects": protected, "enemies": divers, "action": action}
    # Avoid calling an unreviewed kit incapable of defending. Offer a team response while the
    # remaining pick can still change it; a complete draft has to solve it through positioning.
    if not backline:
        return None
    names = [a["name"] for a in backline]
    action = "Hold separate angles that can both fire on the diver's landing spot."
    if len(allies) < TEAM_SIZE:
        action += " Use an open pick for a teammate who can interrupt the dive."
    return {"name": None, "protects": names, "enemies": divers, "action": action}


def carrier_plan(mode, allies, assignments):
    role = CARRIER_SLOTS.get(mode)
    if not role or not allies:
        return None
    slot, label = role
    tools = CARRIER_TOOLS[mode]
    if len(allies) < TEAM_SIZE:
        # Commit provisionally only when a pick has a specific, reviewed tool for the job.
        candidate = next((name for name in tools if any(a["name"] == name for a in allies)), None)
        if candidate is None:
            return None
        reason = "Of the picks shown, this is the carrier option. " + tools[candidate]
    else:
        entry = next((a for a in assignments if a["start"] == slot and a["cls"] != "Unclassified"), None)
        if entry is None:
            return None
        candidate = entry["name"]
        reason = tools.get(candidate)
        if not reason:
            reason = ("Collect after a lane forces the enemy back. Give the gems a clear route home."
                      if mode == "Gem Grab" else
                      "Take the first safe touch, then release the ball to the teammate with the open scoring angle.")
    return {"name": candidate, "job": label, "reason": reason}


def possible_replies(state, allies, enemies, carrier, defense, opening_jobs):
    if (state.mode not in RANKED_MODES or not allies or len(enemies) >= TEAM_SIZE
            or state.rank_bracket in ("Bronze", "Silver", "Gold", "Diamond")
            or any(b["cls"] == "Unclassified" for b in allies + enemies)):
        return []
    taken = {b["id"] for b in allies + enemies} | set(state.bans)
    available = {b.name: b for b in reference.pickable_brawlers()
                 if b.id not in taken and b.cls != "Unclassified"}
    replies = []
    front = [a for a in sorted(allies, key=lambda a: a["id"]) if a["cls"] in ("Tank", "Assassin")]
    backline = _backline(allies)

    def add(name, threat, adjustment, target=None):
        candidate = available.get(name)
        if candidate is None or len(replies) >= 3:
            return
        # Run the same bounded role assignment used when this pick actually locks. In
        # particular, a new defender can leave the mine to a different teammate.
        extra = {"id": candidate.id, "name": name, "cls": candidate.cls}
        _, _, next_carrier, next_defense = opening_jobs([*enemies, extra])
        changes = []
        carrier_name = next_carrier["name"] if next_carrier else None
        if next_carrier and (not carrier or carrier_name != carrier["name"]):
            job = "collects the gems" if state.mode == "Gem Grab" else "takes the first ball touch"
            changes.append(f"{carrier_name} {job}.")
        if next_defense and next_defense["name"] and (not defense or next_defense["name"] != defense["name"]):
            changes.append(f"Keep {next_defense['name']}'s Super ready to cover the dive.")
        if "{target}" in adjustment and target is None:
            covered = next_defense["protects"] if next_defense else [a["name"] for a in backline]
            target = carrier_name if carrier_name in covered or not covered else covered[0]
        changes.append(adjustment.format(target=target, carrier=carrier_name or "the gem carrier"))
        replies.append({"name": name, "threat": threat, "adjustment": " ".join(changes)})

    # These project a change to a known ally's job; leave the list empty if no rule applies.
    thrower = next((a["name"] for a in backline if a["cls"] == "Artillery"), None)
    if thrower or any(a["name"] == "Rico" for a in allies):
        target = thrower or "Rico"
        add("Brock", "Can destroy the walls that make this firing angle work.",
            f"Keep a second piece of cover available for {target}. Move there if Brock opens the first wall.")
    if len(front) >= 2:
        add("Gale", "Can push both advancing lanes back with the same Super.",
            f"Send {front[0]['name']} and {front[1]['name']} in on separate angles and stagger their engages.")
    if sum(a["cls"] == "Tank" for a in front) >= 2:
        add("Colette", "Her basic attack scales with the target's current health.",
            "Split the tanks across lanes so she has to choose one target. Bring the other in after she spends ammo.")
    if carrier and carrier["job"] == "Gem carrier" and carrier["name"] not in ("Janet", "Gray"):
        add("Gene", "A pull can take the gems straight through the front line.",
            "Move {carrier} off Gene's direct firing line as soon as his Super is charged.")
    # A revealed diver already assigns this job. Only surface a second diver when there is
    # a different tactical change (like wall removal or displacement, handled above).
    if backline and not defense:
        names = [a["name"] for a in backline]
        # Wall-dependent allies give Gigi a distinct route past the cover they need. Other
        # replies address the exposed carrier/backliner, even when a tank has the ball.
        breach_target = thrower or ("Rico" if "Rico" in names else None)
        dive_order = (["Gigi"] if breach_target else []) + [n for n in _DIVE if n != "Gigi"]
        for name in dive_order:
            threat, adjustment = _DIVE[name]
            add(name, threat, adjustment, target=breach_target if name == "Gigi" else None)
    return replies
