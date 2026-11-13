# Gut advisor: with vs without the stored deck analysis

Same live advisor code, same deck (your saved Gut + Agent list), prompt v2, model routing as in the app. The only difference is whether the DECK ANALYSIS block (lab_reports/gut-analysis-block.txt) is in the deck context. Judge which justifications are more specific and more correct.

## Q1. Suggest 3 swaps to tighten this deck. For each, tell me why.

### WITHOUT the analysis (sonnet-5-5, 54s)

%%IDENTITY:BR%%Gut works by feeding an attack trigger and Agent of the Iron Throne's drain a steady supply of sacrifice fodder. So I looked for dead or off-plan slots and replaced them with cards that make or recycle fodder. The three proposals are below.

1. **[[Red Elemental Blast]] → [[Academy Manufactor]].** REB only does anything against blue, and you can't count on that at a four-player table. Manufactor turns every Treasure you make into a Treasure, a Clue and a Food. Each of those is an artifact for Gut to sacrifice, and each one dying triggers Agent. It stacks with [[Stridehangar Automaton]], which adds a Thopter to the same batch of tokens. [[Pitiless Plunderer]], [[Deadly Dispute]], [[Big Score]], [[Prized Statue]] and [[Warren Soultrader]] all get better with it. It's also a 3-mana artifact creature, so it works with [[Foundry Inspector]], [[Imotekh the Stormlord]] and your recursion pieces.

2. **[[Bolt Bend]] → [[Reassembling Skeleton]].** Bolt Bend costs 4 mana in a deck that rarely has a power-4 creature, and it only redirects a spell. Skeleton is fodder you can reuse every turn. Sacrifice it when you attack, pay {1}{B} to bring it back, and each cycle gives you a 4/1 menace Skeleton from Gut, a drain from Agent, a ping from [[Mayhem Devil]] and a Treasure from Plunderer. It's the cheapest repeatable fodder you can add, and you only have 19 creatures. [[Juri, Master of the Revue]] is the alternative. She grows on every sacrifice and pings when she dies, but she's legendary and dies to anything. I prefer Skeleton because it keeps working after a removal spell.

3. **[[Salvaging Station]] → [[Fable of the Mirror-Breaker // Reflection of Kiki-Jiki]].** Station is a 6-mana do-nothing in a deck that otherwise sits at 3 or less, and the only thing it really loops is MV ≤1 artifacts. Fable is a 3-mana play that gives you:
- A Goblin token that attacks, which turns Gut on, and makes Treasure when it does.
- A discard-and-draw step that converts your spare lands and baubles into cards.
- A flipped Reflection that copies a nonlegendary creature each turn, such as [[Scrap Trawler]] or [[Mayhem Devil]]. The copy is sacrificed at end of turn, which is more fodder and another Agent trigger.

You give up the Imotekh/Station/[[Krark-Clan Ironworks]] loop, but that line has 14 MV across three pieces and still needs a payoff. You have other combos in the list, and this one is the least reliable.

I didn't touch the lands or interaction. You have plenty of removal, and the 36 land sources are propped up by Sol Ring, the baubles and Treasure makers, so I'd leave them for now.

I've put the three swaps in the panel below. Take them one at a time, since they're independent. If you'd rather keep Salvaging Station for the Imotekh line, tell me and I'll find another cut for Fable.

[Proposed change: add Academy Manufactor / cut Red Elemental Blast - REB is dead outside blue matchups. Manufactor turns every Treasure into Treasure + Clue + Food, which is three sacrifice-fodder artifacts for Gut and three Agent drain triggers, and it stacks with Stridehangar Automaton.]
[Proposed change: add Reassembling Skeleton / cut Bolt Bend - Bolt Bend is a 4-mana redirect that rarely gets its discount. Skeleton is recurring fodder: each cycle feeds Gut, Agent, Mayhem Devil and Pitiless Plunderer.]
[Proposed change: add Fable of the Mirror-Breaker // Reflection of Kiki-Jiki / cut Salvaging Station - A 6-mana Station is out of place in a low-curve deck. Fable gives an attacker for Gut, Treasure, looting, then a nonlegendary creature copy each turn that is sacrificed at end of turn as more fodder.]

### WITH the analysis (sonnet-5-5, 28s)

%%IDENTITY:BR%%
Gut is mostly an amplifier here. The real engine is the 99: cheap artifacts that replace themselves, recursion, free sacrifice outlets, and drain. Your weak spot is the **instant-speed creature outlets** (1 of 3, with [[Warren Soultrader]] alone) and the **drain payoffs** (2 of 6). So I'd spend the swaps there.

1. **[[Junk Diver]] → [[Yawgmoth, Thran Physician]].**
   - Diver is your lowest-scoring nonland card. It can't join the KCI loop, and its ceiling is about the same as its floor.
   - Yawgmoth is a repeatable outlet that draws a card per creature, so your Skeletons, Necrons and Robots become cards instead of just chump blocks. The -1/-1 counters also clear hatebears.
   - Each sacrifice still pays through Agent and [[Mayhem Devil]].
   - The cost is one more mana (4 instead of 3) and a creature that dies to removal. He's only a 2/4, so you pay 1 life each activation.

2. **[[Weapons Manufacturing]] → [[Phyrexian Altar]].**
   - Manufacturing is a do-little enchantment when you draw it late. It also only triggers on nontoken artifacts, and a lot of your fodder is Treasures, Robots and Necrons.
   - Altar is an instant-speed outlet that turns each creature death into mana. It's an artifact itself, so Gut and KCI can eat it.
   - It also gives Gut's Skeletons and Imotekh's tokens a use when removal is coming. You lose a bit of Munitions damage in the Station loop, but Altar helps you survive a wipe, which matters more.

3. **[[Thespian's Stage]] → Swamp.**
   - Stage only pays off by copying Cabal Coffers, and you can barely power Coffers.
   - Your black is demanding: [[Ultron the Annihilator]] and [[Imotekh the Stormlord]] need BB, [[Bolas's Citadel]] needs BBB, and now Yawgmoth needs BB.
   - You already run plenty of colorless lands (Ruin, Fair, Mirrex, Reliquary, Spire, Vault, Caverns). Swapping one for a Swamp helps your colors. It also gives Coffers and Urborg something to count, and it keeps your land count where it is.

If you want to push further, [[Gemstone Caverns]] and [[Evereth, Viceroy of Plunder]] are next. Evereth is sorcery-speed, but she's in a Plunderer combo, so I'd keep her unless you want a [[Yahenni, Undying Partisan]]-style free outlet instead.

The three swaps are in the panel below. Accept or reject each one separately.

[Proposed change: add Yawgmoth, Thran Physician / cut Junk Diver - Diver can't join the KCI loop and has the lowest ceiling in the list. Yawgmoth is a repeatable instant-speed creature outlet that draws per sacrifice, and every sacrifice still drains through Agent and Mayhem Devil. Your list has only one such outlet.]
[Proposed change: add Phyrexian Altar / cut Weapons Manufacturing - Manufacturing only triggers on nontoken artifacts and is dead late. Altar is a second instant-speed creature outlet that also gives Gut's Skeletons and Imotekh's tokens value before a wipe, and it's an artifact that KCI and Gut can sacrifice.]
[Proposed change: add Swamp / cut Thespian's Stage - Stage only does something by copying Cabal Coffers, which this two-color deck barely powers. A Swamp helps your BB and BBB costs (Ultron, Imotekh, Citadel, Yawgmoth) and powers Coffers, and it keeps the land count the same.]

## Q2. Is Ashnod's Altar worth adding to this deck?

### WITHOUT the analysis (sonnet-5-5, 21s)

%%IDENTITY:BR%%

[[Ashnod's Altar]] is a decent add but not an essential one. It's a modest upgrade over your weakest slots, and I wouldn't pay $16 for it unless you want the extra redundancy.

**What it does here.** Gut turns a sacrifice into a 4/1 menace attacker, and the rest of the deck feeds on creatures dying. [[Mayhem Devil]], [[Pitiless Plunderer]], [[Agent of the Iron Throne]] and [[Ultron the Annihilator]] all trigger off a sacrifice. The Altar is a 3-mana outlet you can use at instant speed. It turns any token you make into {C}{C}: Skeletons, Thopters, Constructs, Robots and Necron Warriors. It also lets you sacrifice a creature in response to removal. That matches what your deck already does.

**Why it isn't a must-have.**
- You already have a lot of outlets: [[Krark-Clan Ironworks]], [[Arcbound Ravager]], [[Grinding Station]], [[Evereth, Viceroy of Plunder]], [[Warren Soultrader]], [[Braids, Arisen Nightmare]] and [[Deadly Dispute]]. The Altar would be about the eighth.
- It only sacrifices creatures. Your 34 artifacts include Treasures, Baubles and Spellbombs, and it can't use any of those. [[Krark-Clan Ironworks]] covers both kinds, so it's the better outlet. The Altar is just the cheaper one at 3 mana instead of 4.
- On its own it does nothing. With no creature to sacrifice it's a dead 3-drop, and 19 creatures is a modest count for an outlet that needs bodies. It's good when you're already going wide and weak when you're stumbling.

**Combos.** It would slot into the existing three-piece Plunderer + Stridehangar Automaton loops. That's 3 pieces, about 10 MV, all permanents that removal can answer, and none of them is a two-card infinite. It adds redundancy without moving you out of Bracket 3, and you'd have to find the pieces anyway.

**If you add it,** I'd swap it for the weakest card in the 99:
- [[Welding Jar]]: it only regenerates an artifact and almost never matters.
- [[Red Elemental Blast]]: it's dead against most Bracket 3 tables.
- [[Bolt Bend]]: you need a power-4 creature to cast it cheaply, and your board is mostly small bodies.

I'd rate the Altar above all three, but I'd rate it below a card that gives you more card advantage or a clock. Do you want me to put up the swap, or look for something that fills a real gap, like closing speed or protecting your engine pieces?

### WITH the analysis (sonnet-5-5, 30s)

%%IDENTITY:BR%%

Yes, it's worth a slot. It fills the thinnest part of your list, and the swap is cheap.

**The gap it fills.** The analysis shows instant-speed creature sac outlets at 1 of 3, with only [[Warren Soultrader]] doing the job. Your artifact side is well covered by [[Krark-Clan Ironworks]], [[Arcbound Ravager]] and [[Grinding Station]]. If a wipe or spot removal hits your creature board, though, you have one way to cash it in. [[Ashnod's Altar]] is free, instant-speed and repeatable. Each creature you sacrifice triggers [[Agent of the Iron Throne]] with Gut out, and also [[Mayhem Devil]] and [[Ultron the Annihilator]]. It also returns two colorless mana per sacrifice, so the fodder pays for the next play.

**What it costs.**
- It only eats creatures. Most of your fodder is noncreature artifacts like the Baubles, [[Chromatic Star]] and [[Ichor Wellspring]], and it can't touch those.
- It's a 3-mana do-nothing until you have bodies.
- Its mana is colorless. That's fine for the artifact suite, but [[Ultron the Annihilator]] and [[Bolas's Citadel]] still need black.
- It costs $16.62, which is a lot for a slot that needs two or more creatures on board.

**Where it overlaps with your list.** It works as a second outlet in the Plunderer lines. [[Pitiless Plunderer]] plus [[Stridehangar Automaton]] with [[Evereth, Viceroy of Plunder]] is already one of your detected combos, and Altar should work the same way. Sacrificing a creature makes a Treasure and a Thopter, and the Thopter is another creature to sacrifice. Altar isn't in the combo checker's results because it isn't in the list yet. I'm reading that line from the card text, not from the checker. It would also make mana on each loop, where Evereth only grows. It also adds an outlet beyond KCI for the Trawler/Retriever lines, as long as you have [[Foundry Inspector]] or [[Crime Novelist]] to make the loop positive. It's a three-piece, payoff-dependent line, so it doesn't change your Bracket 3 standing, and it isn't a Game Changer.

**What I'd cut for it.**
- [[Weapons Manufacturing]] is my first pick. The analysis rates it as fringe, it only triggers on nontoken artifacts, and it does little when drawn late.
- [[Evereth, Viceroy of Plunder]] is the second option. It's a sorcery-speed outlet, so Altar does its job better. You'd lose a flying body and its death-trigger burst.
- [[Junk Diver]] is the lowest-scored card in the list, but it's one of your loop pieces. I'd cut it last.

**One alternative.** [[Phyrexian Altar]] came up in the analysis as a similar outlet, and it makes colored mana. In a deck with BBB Citadel and BB Ultron, that has a real case. You get 1 mana per sacrifice instead of 2, so it's worse for burst turns. If you want fixing, take Phyrexian. If you want the biggest mana on a combo turn, take Ashnod's.

Want me to put up the Weapons Manufacturing swap?

## Q3. What's the weakest part of this deck right now, and what would you change?

### WITHOUT the analysis (sonnet-5-5, 45s)

%%IDENTITY:BR%%

The weakest part is **payoff redundancy**. The deck is great at making artifacts and creatures die, and 14 combo lines can loop that. But almost all of them say "needs a separate payoff," and the payoffs are thin.

[[Gut, True Soul Zealot]] with [[Agent of the Iron Throne]] is the cleanest drain. It's a 3-mana 2/2 that has to stay on the battlefield, though. Past that you have [[Ultron the Annihilator]], [[Mayhem Devil]], [[Evereth, Viceroy of Plunder]] and [[Bolas's Citadel]], which are fine but mostly 3–6 mana. If Gut eats a removal spell in response to a loop, you've built a big engine with nothing to cash it in. You want a couple of cheap bodies that each turn "artifact died" into damage, so any loop closes the game.

Dead and low-impact slots make this worse:
- [[Red Elemental Blast]] only does anything against blue.
- [[Bolt Bend]] costs 4 unless you control a creature with power 4 or more, and your deck rarely does. It's also narrow.
- [[Welding Jar]] is mostly just a 0-mana body to sacrifice.
- [[Gemstone Caverns]] is a colorless land that rarely gets its upside. This deck wants colored mana for [[Bolas's Citadel]], [[Braids, Arisen Nightmare]], [[Imotekh the Stormlord]] and [[Bedevil]]. It already runs a lot of colorless utility lands.

I'd make these swaps:
- **[[Disciple of the Vault]] for [[Red Elemental Blast]].** It's a 1-mana drain on every artifact death. It stacks with Gut's Agent trigger and works as early fodder.
- **[[Reckless Fireweaver]] for [[Bolt Bend]].** It pings each opponent whenever an artifact enters. Your Ironworks and recursion loops make artifacts enter over and over, so it's a second payoff, and it hits on the "enters" side where most of your payoffs hit on the "dies" side.
- **[[Academy Manufactor]] for [[Welding Jar]].** You already make Treasures with [[Prized Statue]], [[Deadly Dispute]], [[Big Score]], [[Pitiless Plunderer]] and [[Warren Soultrader]]. With [[Stridehangar Automaton]] you get a Thopter on top. It turns every Treasure into a Clue and a Food too, and that's more fodder for Gut. It's a 3-drop in a crowded slot, but it replaces a 0-drop that did nothing.
- **[[Haunted Ridge]] for [[Gemstone Caverns]].** It's a dual that enters untapped from turn 3 on, so it's better than a colorless land when your spells have heavy black costs.

I left [[Wishclaw Talisman]] alone. It's your only real tutor for [[Krark-Clan Ironworks]] and it hands the opponent a tutor too. That's a real cost, but it's your call. If your pod gets nervous about it, [[Marionette Master]] is the 6-mana drain finisher I'd try in its place.

I've put the four swaps below for you to accept or reject. The first two add cheap drain payoffs, so a loop still wins if Gut gets removed. The third adds fodder, and the fourth fixes your colors. Want me to look at the colorless-heavy mana base next?

[Proposed change: add Disciple of the Vault / cut Red Elemental Blast - REB only hits blue. Disciple is a 1-mana drain on every artifact death, stacking with Gut's Agent trigger and adding redundancy if Gut is removed.]
[Proposed change: add Reckless Fireweaver / cut Bolt Bend - Bolt Bend rarely gets its discount without a power-4 creature. Fireweaver pings each opponent whenever an artifact enters, a second payoff for your recursion and Ironworks loops.]
[Proposed change: add Academy Manufactor / cut Welding Jar - Triples your Treasure makers into Treasure, Clue and Food (and a Thopter with Stridehangar Automaton). That's plenty of sacrifice fodder for Gut.]
[Proposed change: add Haunted Ridge / cut Gemstone Caverns - Gemstone Caverns is a colorless land that rarely gets its upside. Haunted Ridge gives you B/R and enters untapped from turn 3, helping the BB and BBB spells.]

### WITH the analysis (sonnet-5-5, 39s)

Your deck has two problems that feed each other. It has plenty of ways to make death triggers and almost no permanents that turn them into damage.

The Baubles, Retriever/Trawler/KCI, Station and Imotekh lines are all fine engines. But the combo check shows 14 combos and every one is "wins on its own: NO". They loop deaths, ETBs and mana, and then need a payoff. Your payoffs are thin: the card lab counts 2 of 6 ([[Mayhem Devil]] and [[Ultron the Annihilator]]). [[Agent of the Iron Throne]] only works if [[Gut, True Soul Zealot]] is on the battlefield, so one removal spell on Gut turns it off. The lab also gives these lines low odds of assembling by the win turn: KCI/Trawler/Retriever is 8% and Station/Imotekh is 18%. A loop you rarely assemble should be backed by payoffs that do something on every normal turn.

The second gap is instant-speed creature outlets (1 of 3 target, just [[Warren Soultrader]]). Your artifacts have KCI and Ravager, but your creatures and Skeletons mostly die to Gut's trigger or to blocks and wipes, and nothing cashes them in.

Here's what I'd swap:
- **[[Disciple of the Vault]] (Recommander)** is the best fit. It's 1 mana and drains whenever an artifact goes to the graveyard from the battlefield. That's your whole deck: Baubles, Treasures, Clues, Constructs. Unlike Agent, it works without Gut.
- **[[Blood Artist]]** triggers on any creature dying, yours or theirs. That matters more at a four-player table, and it also gives wipes like [[Blasphemous Act]] and [[Toxic Deluge]] a payoff when Gut is gone.
- **[[Phyrexian Altar]]** is a free instant-speed creature outlet. It turns Skeletons, Necrons and Robots into mana before a wipe or a block, and every death still triggers your drain.
- **[[Yawgmoth, Thran Physician]]** is a second creature outlet that draws a card per sacrifice. It also picks off X/1 utility creatures. It costs {2}{B}{B}, so it competes with your other 4-drops.

Cuts, weakest first:
- **[[Junk Diver]]** is the lab's lowest-scored card. It can't take part in the KCI loop, so its ceiling is no higher than its floor.
- **[[Bolt Bend]]** costs 4 mana unless you control a power-4 creature, which you rarely do. It's a reactive card in a deck that wants to be doing things.
- **[[Red Elemental Blast]]** only hits blue. It's fine if your pod is blue-heavy, but it's the first thing I'd cut otherwise.
- **[[Weapons Manufacturing]]** only triggers on nontoken artifacts, and it's low-odds to ever matter. I'd rather have the outlet.
- **[[Thespian's Stage]]** is a colorless land whose payoff, [[Cabal Coffers]], is itself one of your lowest-scored cards. With BBB in [[Bolas's Citadel]] and BB in several others, a [[Swamp]] does more. This keeps your land count the same.

If you'd rather keep Red Elemental Blast for a blue-heavy table, swap it for [[Zulaport Cutthroat]] and keep the Altar instead of the Stage swap. I'd leave [[Descent into Avernus]] and [[Wishclaw Talisman]] alone for now. They carry real table-politics risk, but they're deliberate ramp and tutor choices, so you should decide on them.

The five swaps are below. Accept the ones you like. Tell me if you'd rather keep Red Elemental Blast for your pod.

[Proposed change: add Disciple of the Vault / cut Junk Diver - Recommander: A 1-mana drain payoff for exactly what your deck does (artifacts hitting the graveyard), and it works without Gut on board, unlike Agent. Junk Diver can't join the KCI loop.]
[Proposed change: add Blood Artist / cut Bolt Bend - Converts any creature death (including opposing creatures and wipes) into drain, adding a payoff that doesn't depend on Gut. Bolt Bend rarely gets its discount.]
[Proposed change: add Phyrexian Altar / cut Red Elemental Blast - You have only one instant-speed creature outlet. Altar lets tokens and Skeletons cash in before wipes or blocks, and each death still drains.]
[Proposed change: add Yawgmoth, Thran Physician / cut Weapons Manufacturing - Second creature outlet that draws a card per sacrifice and kills small utility creatures; a better use of a slot than a do-little enchantment.]
[Proposed change: add Swamp / cut Thespian's Stage - Stage's payoff (Cabal Coffers) is weak here, and your black costs (BBB Citadel, several BB) want another colored source. Land count stays the same.]

## Q4. Which 3 cards in the deck pull the least weight?

### WITHOUT the analysis (sonnet-5-5, 13s)

%%IDENTITY:BR%%

Gut is a sacrifice outlet here, and the deck wins by chaining artifact sacrifice and recursion (KCI, Trawler, Retriever, Plunderer + Automaton) into drain triggers or [[Bolas's Citadel]]. The three cards that do the least for that plan:

1. **[[Red Elemental Blast]]**: This is a sideboard card. It does nothing unless someone at the table is playing blue, and even then it's a one-for-one that doesn't advance your engine. Even in a blue pod, it's worse than a flexible removal spell. It's the clearest cut.

2. **[[Bolt Bend]]**: It costs 4 mana, or 1 if you control a creature with power 4 or more. Your creatures are mostly 1/1s to 3/4s, and the only real 4-power sources are Evereth or Crime Novelist after a few sacrifices, plus a pumped Ravager. You'd usually pay the full 4 for a situational redirect. It's also reactive and does nothing for the engine.

3. **[[Salvaging Station]]**: It costs 6 and only returns noncreature artifacts with mana value 1 or less. The Imotekh loop it enables needs four pieces and 14 mana value of setup. You already have more consistent loops through KCI, [[Scrap Trawler]] and [[Myr Retriever]]. A 6-mana do-nothing is the worst card to draw late, and you can't afford it early.

**Close calls:** [[Wishclaw Talisman]] hands an opponent a tutor, and that's a real cost in a 4-player pod. [[Descent into Avernus]] is symmetrical and damages you too, and you'd only want it if you're planning to Citadel through the life loss. [[Ripples of Undeath]] is slow and costs life every turn. If you play at a tighter table, I'd look at those next.

Want me to put up swaps? If so, tell me what you want those slots to be. The deck has plenty of draw already, so I'd lean toward more cheap artifact fodder that makes treasure or tokens, or a cheap sacrifice-payoff piece. Another land is also an option, since you're running 36 land sources against the usual ~38.

### WITH the analysis (sonnet-5-5, 24s)

%%IDENTITY:BR%%

Your engine is the 99: cheap artifacts, recursion and free sac outlets. Gut and Agent are the drain layer on top. So I judged each card by whether it feeds that loop or covers a real gap, and these three do neither well.

1. **[[Bolt Bend]].** This is my clearest cut. It costs {3}{R} unless you control a power-4 creature, and your 4-power bodies are mostly Gut's Skeletons, which show up tapped and attacking on your own turn. On an opponent's turn you usually can't discount it. It's a redirect with no artifact, sacrifice or recursion angle, so it's a conditional 4-mana spell in a deck that wants to spend mana on loop pieces.

2. **[[Junk Diver]].** It's a 3-mana 1/1 flyer that does what [[Myr Retriever]] does for a point more mana. It can't be returned by [[Scrap Trawler]] in the loop the way Retriever can, because Trawler needs strictly lesser mana value. It shows up in two [[Krark-Clan Ironworks]] lines, but only as a stand-in for a piece you already run. The card lab scores it lowest in the list, with a ceiling about equal to its floor. The cost of cutting it is a little grindy redundancy after a wipe.

3. **[[Thespian's Stage]].** It's a colorless land whose payoff is copying [[Cabal Coffers]] or [[Urborg, Tomb of Yawgmoth]], and the Coffers plan itself scores poorly here. You're a two-color deck with heavy {B}{B} and {R} costs, so this land mostly taxes your colors. Swap it for a colored source or a land that earns its slot, not for a nonland card, so the land count doesn't drop.

**Next in line:** [[Weapons Manufacturing]] only triggers on nontoken artifacts, so your Treasures, Necrons and Robots make nothing. [[Evereth, Viceroy of Plunder]] is a sorcery-speed outlet in a deck that wants instant ones. I'd also look at [[Red Elemental Blast]]. It's dead unless your pod has blue, and it's great if it does, so that one depends on your table.

For the three slots, the thinnest area in the list is instant-speed creature sac outlets, where you have only [[Warren Soultrader]]. [[Yawgmoth, Thran Physician]] or [[Yahenni, Undying Partisan]] would fix that. A cheap rock like [[Mind Stone]] would also add ramp that doubles as fodder.

Want me to put up those three as swaps? If so, do you want the replacements to be more outlets, more ramp, or interaction?
