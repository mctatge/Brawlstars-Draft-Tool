"""Situations where each gadget's current mechanics help, from the bundled kit descriptions.

Read each pair as alternatives. A play can match one terrain cue and one enemy cue,
even if several apply. The order within a cue list only breaks ties for the explanation.
Both gadget names must still match the catalog. Recheck these on kit reworks.
"""
from typing import NamedTuple


class Play(NamedTuple):
    gadget: str
    action: str
    terrain: tuple[str, ...]
    threats: tuple[str, ...]


PLAYS = {
    "8-Bit": (
        Play("Cheat Cartridge", "Warp back to the booster", ("walls",), ("dive",)),
        Play("Extra Credits", "Keep firing down the lane", ("open", "choke"), ("tanks", "ranged")),
    ),
    "Alli": (
        Play("Feed The Gators", "Recover health in close trades", ("choke",), ("tanks",)),
        Play("Cold-Blooded", "Trigger rage to close the gap", ("open", "water"), ("ranged", "marksman")),
    ),
    "Amber": (
        Play("Fire Starters", "Control ranged lanes with oil", ("open", "choke"), ("clear_lanes",)),
        Play("Dancing Flames", "Keep the flames close", ("bushy",), ("dive", "melee")),
    ),
    "Angelo": (
        Play("Stinging Flight", "Leap out of reach", ("open", "bushy"), ("engage", "rush")),
        Play("Master Fletcher", "Pierce the cover", ("breach",), ("behind_cover",)),
    ),
    "Ash": (
        Play("Chill Pill", "Trade rage for health", ("choke",), ("rush", "tanks")),
        Play("Rotten Banana", "Build rage before closing in", ("open",), ("ranged",)),
    ),
    "Barley": (
        Play("Sticky Syrup Mixer", "Slow the approach", ("choke", "bushy"), ("engage", "rush")),
        Play("Herbal Tonic", "Heal teammates between trades", ("open", "walls"), ("ranged", "thrower")),
    ),
    "Bea": (
        Play("Honey Molasses", "Slow enemies around the hive", ("choke",), ("engage", "rush")),
        Play("Rattled Hive", "Send bees down the lane", ("open",), ("ranged", "marksman")),
    ),
    "Belle": (
        Play("Nest Egg", "Trap the approach", ("choke", "bushy"), ("engage", "rush")),
        Play("Reverse Polarity", "Bounce a shot around cover", ("walls",), ("behind_cover",)),
    ),
    "Berry": (
        Play("Friendship Is Great", "Push attackers off your team", ("bushy",), ("engage", "rush")),
        Play("Secret Formula", "Extend the puddle", ("choke",), ("tanks", "stationary")),
    ),
    "Bibi": (
        Play("Vitamin Booster", "Heal while closing the gap", ("open",), ("ranged", "marksman")),
        Play("Extra Sticky", "Slow the enemy push", ("choke",), ("rush", "tanks")),
    ),
    "Bo": (
        Play("Super Totem", "Charge Supers behind the front line", ("open",), ("ranged",)),
        Play("Tripwire", "Time your mines to catch a push", ("choke", "bushy"), ("rush", "tanks")),
    ),
    "Bolt": (
        Play("Oil Change", "Shield the approach", ("open",), ("marksman",)),
        Play("Bouncy Ball", "Jump in and break cover", ("breach", "water"), ("behind_cover", "thrower", "crossfire")),
    ),
    "Bonnie": (
        Play("Sugar Rush", "Strafe and reload faster", ("open",), ("ranged", "marksman")),
        Play("Crash Test", "Knock enemies back after landing", ("choke",), ("rush", "dive")),
    ),
    "Brock": (
        Play("Rocket Laces", "Jump clear of danger", ("bushy",), ("engage", "rush")),
        Play("Rocket Fuel", "Blast a path through cover", ("opening", "walls"), ("behind_cover",)),
    ),
    "Bull": (
        Play("T-Bone Missile", "Heal with a ranged hit", ("open",), ("ranged",)),
        Play("Stomper", "Slow enemies at close range", ("choke", "bushy"), ("rush", "tanks")),
    ),
    "Buster": (
        Play("Utility Belt", "Heal teammates under fire", ("choke",), ("attrition", "barrage")),
        Play("Slo-Mo Replay", "Pull a target into reach", ("open", "bushy"), ("marksman", "shots")),
    ),
    "Buzz": (
        Play("Reserve Buoy", "Grapple across the gap", ("open", "water"), ("ranged", "thrower")),
        Play("X-Ray-Shades", "Scout the bushes before engaging", ("scout",), ("ambush",)),
    ),
    "Byron": (
        Play("Shot In The Arm", "Heal between exchanges", ("open",), ("marksman", "snipers")),
        Play("Booster Shots", "Cover the approach with extra darts", ("choke", "bushy"), ("rush", "dive")),
    ),
    "Carl": (
        Play("Heat Ejector", "Leave a burning trail", ("choke",), ("tanks", "stationary")),
        Play("Flying Hook", "Pull yourself across the lane", ("water", "open"), ("ranged", "thrower")),
    ),
    "Charlie": (
        Play("Spiders", "Send spiders to draw fire", ("open",), ("screen",)),
        Play("Personal Space", "Cocoon to survive a rush", ("bushy",), ("dive", "rush")),
    ),
    "Chester": (
        Play("Prankster's Surprise", "Trap the approach", ("choke", "bushy"), ("rush", "engage")),
        Play("Candy Beans", "Buff up before crossing", ("open",), ("ranged",)),
    ),
    "Chuck": (
        Play("Rerouting", "Remove a post to reset your route", ("open", "sparse_cover"), ("stationary",)),
        Play("Ghost Train", "Run the train through walls", ("breach",), ("behind_cover",)),
    ),
    "Clancy": (
        Play("Snappy Shooting", "Farm tokens on the front line", ("choke",), ("tanks",)),
        Play("Tactical Retreat", "Dash away and reload", ("open",), ("engage", "ranged")),
    ),
    "Colette": (
        Play("Na-Ah", "Interrupt an incoming attack", ("bushy",), ("dive",)),
        Play("Gotcha", "Heal while trading hits", ("open", "choke", "walls"), ("tanks", "ranged", "shots", "burst")),
    ),
    "Colt": (
        Play("Speedloader", "Slow the approach to line up your burst", ("sparse_cover", "open"), ("engage", "rush", "ranged", "crossfire")),
        Play("Silver Bullet", "Break cover to open a lane", ("breach",), ("behind_cover",)),
    ),
    "Cordelius": (
        Play("Replanting", "Jump to a new angle", ("breach", "water"), ("behind_cover", "thrower")),
        Play("Poison Mushroom", "Silence an attacker", ("open",), ("rush", "engage")),
    ),
    "Cosmo": (
        Play("Planetary Pushback", "Push enemies off the approach", ("choke",), ("tanks",)),
        Play("Telescope Trap", "Reveal enemies and block their movement skills", ("bushy",), ("stealth", "dive")),
    ),
    "Crow": (
        Play("Instapoison", "Cash in poison for a shield", ("choke",), ("rush", "dive")),
        Play("Slowing Toxin", "Slow a target for follow-up shots", ("open",), ("ranged", "tanks")),
    ),
    "Damian": (
        Play("Spiritual Healing", "Heal a teammate holding ground", ("choke",), ("tanks", "thrower")),
        Play("Wall Of Sound", "Put cover between the teams", ("open", "sparse_cover"), ("shots", "marksman")),
    ),
    "Darryl": (
        Play("Recoiling Rotator", "Recharge your roll with extra hits", ("open",), ("tanks",)),
        Play("Tar Barrel", "Keep targets close after a roll", ("choke", "bushy"), ("ranged", "rush")),
    ),
    "Doug": (
        Play("Double Sausage", "Double your healing for a teammate", ("open",), ("attrition",)),
        Play("Extra Mustard", "Burst enemies up close", ("bushy", "choke"), ("tanks", "engage")),
    ),
    "Draco": (
        Play("Upper Cut", "Interrupt a close attacker", ("choke",), ("dive", "rush")),
        Play("Last Stand", "Survive the last stretch of a push", ("open",), ("ranged", "burst")),
    ),
    "Dynamike": (
        Play("Fidget Spinner", "Move faster while scattering explosives", ("open",), ("dive",)),
        Play("Satchel Charge", "Stun targets for a follow-up", ("choke", "walls"), ("tanks", "stationary")),
    ),
    "Edgar": (
        Play("Lets Fly", "Reach the backline with the scarf", ("open", "walls"), ("ranged", "thrower")),
        Play("Hardcore", "Shield the landing", ("choke", "bushy"), ("burst", "rush", "tanks")),
    ),
    "El Primo": (
        Play("Suplex Supplement", "Grab a close target", ("choke", "bushy"), ("rush", "tanks", "ambush")),
        Play("Asteroid Belt", "Clear incoming shots", ("open",), ("shots", "marksman")),
    ),
    "Emz": (
        Play("Friendzoner", "Push a diver out of melee range", ("bushy",), ("engage", "rush")),
        Play("Acid Spray", "Send spray through walls", ("breach",), ("behind_cover",)),
    ),
    "Eve": (
        Play("Gotta Go", "Jump away from pressure", ("open", "bushy"), ("engage", "rush")),
        Play("Motherly Love", "Use hatchlings to sustain your team", ("choke",), ("attrition",)),
    ),
    "Fang": (
        Play("Corn-Fu", "Scatter popcorn across the approach", ("open",), ("ranged", "crossfire")),
        Play("Roundhouse Kick", "Stun enemies after diving in", ("choke", "bushy"), ("rush", "tanks")),
    ),
    "Finx": (
        Play("Back To The Finxture", "Rewind to safety and recover ammo", ("open",), ("engage", "marksman")),
        Play("No Escape", "Freeze an advancing target", ("choke",), ("tanks", "rush")),
    ),
    "Frank": (
        Play("Active Noise Canceling", "Protect your swing from interrupts", ("choke",), ("control",)),
        Play("Irresistible Attraction", "Pull targets into hammer range", ("open",), ("ranged", "marksman")),
    ),
    "Gale": (
        Play("North Wind Wall", "Redirect incoming shots", ("open", "sparse_cover"), ("shots", "marksman")),
        Play("Twister", "Block a close push with the tornado", ("choke",), ("rush", "dive")),
    ),
    "Gene": (
        Play("Lamp Blowout", "Push attackers back and heal", ("bushy",), ("engage", "rush")),
        Play("Vengeful Spirits", "Pressure distant targets with homing shots", ("open",), ("ranged", "marksman")),
    ),
    "Gigi": (
        Play("Longer Strings", "Charge your Super from farther out", ("open",), ("thrower", "stationary")),
        Play("Disappearing Act", "Hide your team's approach", ("choke",), ("marksman", "snipers")),
    ),
    "Glowy": (
        Play("Slippery Savior", "Dash out and heal", ("open",), ("engage", "marksman")),
        Play("More Lumens", "Boost tether damage and healing", ("choke",), ("tanks",)),
    ),
    "Gray": (
        Play("Walking Cane", "Pull a target out of position", ("open",), ("marksman", "ranged")),
        Play("Grand Piano", "Force enemies away from cover", ("choke",), ("stationary", "behind_cover")),
    ),
    "Griff": (
        Play("Piggy Bank", "Blast open the approach", ("breach",), ("behind_cover",)),
        Play("Coin Shower", "Hold a lane with sustained damage", ("sparse_cover", "choke"), ("tanks", "stationary")),
    ),
    "Grom": (
        Play("Watchtower", "Expose hidden approaches", ("scout",), ("ambush",)),
        Play("Radio Check", "Burst a target with three throws", ("choke",), ("stationary", "tanks")),
    ),
    "Gus": (
        Play("Kooky Popper", "Burst enemies near spirits", ("choke",), ("tanks",)),
        Play("Knockback Spirit", "Knock back the attacker", ("bushy",), ("dive",)),
    ),
    "Hank": (
        Play("Water Balloons", "Slow the push with a balloon", ("choke",), ("rush",)),
        Play("Barricade", "Reduce damage while charging up", ("open", "walls"), ("ranged", "burst")),
    ),
    "Jacky": (
        Play("Pneumatic Booster", "Sprint to close the gap", ("open",), ("ranged", "marksman")),
        Play("Rebuild", "Restore cover for close fights", ("walls",), ("breaker",)),
    ),
    "Jae-Yong": (
        Play("Weekend Warrior", "Boost your damage for a trade", ("open",), ("tanks",)),
        Play("Time For A Slow Song", "Lay down slowing trails", ("choke",), ("engage", "rush")),
    ),
    "Janet": (
        Play("Drop The Bass", "Check hidden paths with the speaker", ("bushy",), ("ambush",)),
        Play("Backstage Pass", "Jump back out of danger", ("walls", "water"), ("engage", "ranged")),
    ),
    "Jessie": (
        Play("Spark Plug", "Slow enemies near the turret", ("choke", "bushy"), ("rush", "engage")),
        Play("Recoil Spring", "Speed up turret fire", ("open",), ("stationary", "tanks")),
    ),
    "Juju": (
        Play("Voodoo Chile", "Combine the elements for a stronger hit", ("choke",), ("tanks",)),
        Play("Elementalist", "Adapt to the terrain", ("water", "bushy"), ("engage", "marksman")),
    ),
    "Kaze": (
        Play("Gracious Host", "Use the speed boost to chase", ("bushy", "choke"), ("thrower", "stationary")),
        Play("Hensojutsu", "Hide your approach", ("open",), ("marksman", "snipers")),
    ),
    "Kenji": (
        Play("Dashi Dash", "Chain dashes to close the gap", ("open",), ("ranged", "crossfire")),
        Play("Hosomaki Healing", "Recover after taking burst damage", ("choke",), ("burst", "rush")),
    ),
    "Kit": (
        Play("Cardboard Box", "Approach unseen", ("open", "sparse_cover"), ("ranged", "thrower")),
        Play("Cheeseburger", "Keep your host alive in a brawl", ("choke",), ("rush",)),
    ),
    "Larry & Lawrie": (
        Play("Order Swap", "Switch to close-range fire", ("bushy",), ("tanks",)),
        Play("Order Fall Back", "Regroup with Lawrie and heal", ("open",), ("engage", "ranged")),
    ),
    "Leon": (
        Play("Clone Projector", "Send a decoy to draw a shot", ("bushy",), ("single",)),
        Play("Lollipop Drop", "Hide your team's rotation", ("open", "choke"), ("ranged", "stationary", "crossfire")),
    ),
    "Lily": (
        Play("Vanish", "Escape a bad trade", ("open",), ("burst", "rush")),
        Play("Repot", "Teleport over cover", ("walls", "water"), ("behind_cover",)),
    ),
    "Lola": (
        Play("Freeze Frame", "Shield the stationary Ego", ("open",), ("shots",)),
        Play("Stunt Double", "Swap out of danger and heal", ("choke",), ("engage", "thrower")),
    ),
    "Lou": (
        Play("Ice Block", "Wait out incoming burst", ("open",), ("burst",)),
        Play("Avalanche", "Build freeze on advancing targets", ("choke", "bushy"), ("tanks", "rush", "engage")),
    ),
    "Lumi": (
        Play("Hit The Lights", "Burn enemies holding their ground", ("walls",), ("stationary",)),
        Play("Grim And Frostbitten", "Make the approach slippery", ("choke",), ("engage", "rush")),
    ),
    "Maisie": (
        Play("Disengage", "Stun and dash away", ("bushy",), ("engage", "dive")),
        Play("Finish Them", "Reload to finish a wounded target", ("open",), ("tanks", "melee", "burst")),
    ),
    "Mandy": (
        Play("Caramelize", "Slow an approaching target", ("bushy",), ("engage", "rush")),
        Play("Cookie Crumbs", "Shoot through cover", ("breach", "choke"), ("behind_cover", "thrower")),
    ),
    "Max": (
        Play("Phase Shifter", "Dash through incoming damage", ("open",), ("burst", "engage", "marksman")),
        Play("Sneaky Sneakers", "Return after a quick push", ("choke",), ("stationary",)),
    ),
    "Meeple": (
        Play("Mansions Of Meeple", "Create cover with dice towers", ("open", "sparse_cover"), ("ranged",)),
        Play("Ragequit", "Stun attackers up close", ("bushy",), ("engage", "rush")),
    ),
    "Meg": (
        Play("Jolting Volts", "Repair the Mecha between trades", ("open",), ("ranged",)),
        Play("Repurpose", "Launch the Mecha into a group", ("choke",), ("rush", "tanks")),
    ),
    "Melodie": (
        Play("Perfect Pitch", "Widen the orbit to reach more targets", ("open",), ("summons",)),
        Play("Interlude", "Shield yourself on the way in", ("choke",), ("burst", "ranged")),
    ),
    "Mico": (
        Play("Clipping Scream", "Slow a target between jumps", ("choke",), ("rush", "tanks")),
        Play("Presto", "Extend the jump to reach the backline", ("open", "water"), ("ranged", "thrower")),
    ),
    "Mina": (
        Play("Windmill", "Block shots on the approach", ("open",), ("shots", "marksman")),
        Play("Capo-What?", "Chain Supers through the front line", ("choke",), ("rush", "tanks")),
    ),
    "Moe": (
        Play("Dodgy Digging", "Build Super faster", ("open",), ("ranged", "thrower")),
        Play("Rat Race", "Knock back a push in the Driller", ("walls",), ("tanks",)),
    ),
    "Mortis": (
        Play("Combo Spinner", "Finish a close fight with extra damage", ("choke", "bushy"), ("rush", "tanks")),
        Play("Creature Of The Night", "Travel to a distant target", ("open", "water"), ("marksman", "thrower")),
    ),
    "Mr. P": (
        Play("Service Bell", "Strengthen a porter holding ground", ("choke",), ("stationary", "tanks")),
        Play("Porter Reinforcements", "Drop a porter on the backline", ("open",), ("ranged", "marksman")),
    ),
    "Najia": (
        Play("Poison Puddles", "Deny ground with poison", ("choke",), ("stationary", "tanks")),
        Play("Najia Jar", "Hide and knock attackers away", ("bushy",), ("dive",)),
    ),
    "Nani": (
        Play("Warpin Time", "Teleport past cover with Peep", ("walls", "water"), ("behind_cover",)),
        Play("Return To Sender", "Reflect a heavy hit", ("open",), ("marksman", "burst")),
    ),
    "Nita": (
        Play("Bear Paws", "Stun enemies near the bear", ("bushy", "choke"), ("rush", "tanks")),
        Play("Faux Fur", "Shield the bear on its approach", ("open",), ("ranged", "shots")),
    ),
    "Nori": (
        Play("Sushi Snack", "Heal through extended trades", ("choke",), ("rush", "burst")),
        Play("Gonna Need A Bigger Net", "Root a target at range", ("open",), ("marksman", "snipers")),
    ),
    "Ollie": (
        Play("Regulate", "Jump in to hypnotize a group", ("choke",), ("rush", "tanks")),
        Play("All Eyez On Me", "Land hypnosis from a distance", ("open",), ("ranged", "marksman", "crossfire")),
    ),
    "Otis": (
        Play("Dormant Star", "Trap the approach with your Super", ("bushy",), ("ambush",)),
        Play("Phat Splatter", "Block a lane with an ink puddle", ("choke",), ("tanks", "stationary")),
    ),
    "Pam": (
        Play("Pulse Modulator", "Heal allies around the turret", ("walls",), ("attrition",)),
        Play("Scrapsucker", "Drain ammo from attackers", ("choke",), ("engage", "tanks")),
    ),
    "Pearl": (
        Play("Overcooked", "Burn a target for extra damage", ("open",), ("tanks", "marksman")),
        Play("Made With Love", "Heal a teammate holding the lane", ("choke",), ("attrition",)),
    ),
    "Penny": (
        Play("Salty Barrel", "Use the barrel as cover", ("open", "sparse_cover"), ("screen", "engage")),
        Play("Trusty Spyglass", "Force enemies to leave cover", ("walls",), ("behind_cover", "stationary")),
    ),
    "Pierce": (
        Play("Bottomless Mags", "Reload to maintain pressure", ("open",), ("ranged", "marksman", "crossfire")),
        Play("You Only Brawl Twice", "Shield up and push attackers away", ("bushy",), ("dive", "rush")),
    ),
    "Piper": (
        Play("Auto Aimer", "Knock back a close attacker", ("bushy",), ("intercept",)),
        Play("Homemade Recipe", "Guide a shot down a ranged lane", ("open", "long_lanes"), ("clear_lanes",)),
    ),
    "Poco": (
        Play("Tuning Fork", "Heal the team through trades", ("open",), ("attrition", "rush")),
        Play("Protective Tunes", "Cleanse disabling effects", ("choke",), ("control",)),
    ),
    "R-T": (
        Play("Out Of Line", "Split immediately to defend up close", ("bushy",), ("engage", "rush")),
        Play("Hacks", "Trigger marks from a distance", ("open",), ("ranged", "marksman")),
    ),
    "Rico": (
        Play("Multiball Launcher", "Use the vending machine for cover", ("open",), ("screen", "engage")),
        Play("Multiball", "Split your shot off a wall", ("bank",), ("behind_cover",)),
    ),
    "Rosa": (
        Play("Grow Light", "Grow cover for the approach", ("open", "sparse_cover"), ("ranged",)),
        Play("Unfriendly Bushes", "Slow enemies hiding in grass", ("scout",), ("ambush",)),
    ),
    "Ruffs": (
        Play("Take Cover", "Block incoming shots with sandbags", ("open",), ("screen",)),
        Play("Air Support", "Force enemies off their position", ("choke", "walls"), ("thrower", "stationary")),
    ),
    "Sam": (
        Play("Magnetic Field", "Pull targets toward the knuckles", ("choke",), ("ranged",)),
        Play("Pulse Repellent", "Push attackers back on impact", ("bushy",), ("rush", "dive")),
    ),
    "Sandy": (
        Play("Sleep Stimulator", "Recover behind cover", ("walls",), ("attrition",)),
        Play("Sweet Dreams", "Interrupt the push with sleep", ("choke",), ("engage", "rush")),
    ),
    "Shade": (
        Play("Longarms", "Reach farther with your next attack", ("open", "water"), ("ranged", "marksman")),
        Play("Jump Scare", "Jump in and interrupt the enemy", ("choke", "bushy"), ("rush", "tanks")),
    ),
    "Shelly": (
        Play("Fast Forward", "Dash and reload for a close fight", ("bushy", "choke"), ("tanks", "rush")),
        Play("Clay Pigeons", "Extend your reach for lane trades", ("open",), ("ranged", "marksman")),
    ),
    "Sirius": (
        Play("A Starr Is Born", "Slow a target and summon a Shadow", ("open",), ("engage", "ranged")),
        Play("Master Of Shadows", "Recall and heal your Shadows", ("choke",), ("tanks",)),
    ),
    "Spike": (
        Play("Popping Pincushion", "Burst close targets with needles", ("choke",), ("tanks", "rush")),
        Play("Life Plant", "Place cover to absorb fire", ("open", "sparse_cover"), ("screen",)),
    ),
    "Sprout": (
        Play("Garden Mulcher", "Use a bush to recover", ("bushy",), ("ambush",)),
        Play("Transplant", "Replace a hedge to cut off a push", ("choke",), ("rush", "engage")),
    ),
    "Squeak": (
        Play("Windup", "Reach farther down the lane", ("open",), ("marksman",)),
        Play("Residue", "Reveal and slow the approach", ("scout", "choke"), ("engage", "rush", "ambush", "stationary")),
    ),
    "Starr Nova": (
        Play("Floaty Time", "Float the team across terrain", ("water", "walls"), ("behind_cover",)),
        Play("Shining Starr Of Friendship And Justice", "Teleport to the energy ball", ("open",), ("marksman", "snipers")),
    ),
    "Stu": (
        Play("Speed Zone", "Help the team dodge and rotate", ("open", "choke"), ("ranged", "shots")),
        Play("Breakthrough", "Dash through cover", ("walls",), ("behind_cover",)),
    ),
    "Surge": (
        Play("Power Surge", "Build the next upgrade faster", ("open",), ("melee",)),
        Play("Power Shield", "Absorb a hit and reload", ("choke",), ("burst", "engage", "marksman")),
    ),
    "Tara": (
        Play("Psychic Enhancer", "Reveal hidden enemies", ("scout",), ("stealth", "ambush")),
        Play("Support From Beyond", "Send Shadows to draw fire", ("open",), ("screen",)),
    ),
    "Thunder Frogs": (
        Play("Double Jumpers", "Cover the lane with extra frogs", ("choke",), ("stationary", "tanks")),
        Play("Soothing Shock", "Heal allies through chip damage", ("open",), ("attrition",)),
    ),
    "Tick": (
        Play("Mine Mania", "Flood the approach with mines", ("choke", "walls"), ("stationary", "tanks")),
        Play("Last Hurrah", "Shield yourself when enemies get close", ("bushy",), ("engage", "rush")),
    ),
    "Trunk": (
        Play("For The Queen", "Spread ants across the approach", ("choke",), ("tanks",)),
        Play("Worker Ants", "Heal through the first hit", ("open",), ("marksman", "burst")),
    ),
    "Vince": (
        Play("Hot Coffee", "Pressure a group with area damage", ("choke", "bushy", "walls"), ("rush", "summons", "stationary", "ranged")),
        Play("Metamothosis", "Collect moths from a safe distance", ("open",), ("marksman",)),
    ),
    "Wendy": (
        Play("Wind-Powered", "Jump to safety", ("walls", "water"), ("engage", "rush")),
        Play("Green Grenade", "Slow targets and cut healing", ("choke",), ("healing", "tanks")),
    ),
    "Willow": (
        Play("Spellbound", "Deal damage before the target escapes", ("open",), ("marksman", "snipers")),
        Play("Dive", "Avoid the incoming attack", ("bushy",), ("engage", "burst")),
    ),
    "Ziggy": (
        Play("Electric Shuffle", "Keep striking the nearest enemy", ("choke",), ("rush", "engage")),
        Play("Now You See Me...", "Teleport to a new angle", ("open", "water"), ("ranged", "thrower")),
    ),
}
