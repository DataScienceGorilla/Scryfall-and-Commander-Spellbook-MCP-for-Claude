"""
Weekly regression tests for the advisor - free (no Anthropic calls), stdlib unittest only.

Guards the things that have broken SILENTLY before: the advisor's searches returning an error
string instead of results (a ChromaDB version that can't read the on-disk corpus), and rules
knowledge dropping out of the system prompt. Run by run_weekly_tests.ps1, or by hand:

    python -m unittest discover -s tests -v
"""
import asyncio
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Throwaway account/state paths so importing the app never touches real player data
# (same setup as smoke_test.py; load_dotenv never overrides variables already set).
_tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("ADVISOR_USERS", "regtest:regtest-pass")
os.environ.setdefault("ADVISOR_PASSWORD", "")
os.environ.setdefault("ADVISOR_SITE_CODE", "regtest-code")
os.environ.setdefault("ADVISOR_SESSION_SECRET", "regtest-secret")
os.environ["ADVISOR_AI_PASSWORD"] = "regtest-ai"
os.environ["ADVISOR_ACCOUNTS_FILE"] = str(_tmp / "accounts.json")
os.environ["ADVISOR_USER_PREFS_FILE"] = str(_tmp / "user_prefs.json")
os.environ["ADVISOR_USER_CHATS_DIR"] = str(_tmp / "user_chats")
os.environ["ADVISOR_USER_PROFILES_DIR"] = str(_tmp / "user_profiles")

import advisor_app  # noqa: E402
import mtg_tools  # noqa: E402
import companions  # noqa: E402
import rulebreakers  # noqa: E402
import rules_hooks  # noqa: E402
from theory_sources import SOURCES  # noqa: E402


def run(coro):
    return asyncio.run(coro)


class ChromaVersion(unittest.TestCase):
    def test_installed_chromadb_matches_pin(self):
        """The server's chromadb must be the version the corpora were written with."""
        import chromadb
        pin = re.search(r"chromadb==([\d.]+)", (REPO / "requirements-advisor.txt").read_text())
        self.assertIsNotNone(pin, "requirements-advisor.txt should pin chromadb==<version>")
        self.assertEqual(chromadb.__version__, pin.group(1),
                         "installed chromadb differs from the pin - the corpora may be unreadable")


class RulesSearch(unittest.TestCase):
    def test_rules_search_returns_rules(self):
        out = run(mtg_tools.mtg_rules_search("commander tax additional cost command zone", 3))
        self.assertNotIn("not available", out)
        self.assertNotIn("Error", out[:200])
        self.assertIn("903", out, "the Commander rules (903.x) should come back for a commander-tax query")

    def test_rules_corpus_size(self):
        col = run(mtg_tools.get_rules_collection_async())
        self.assertIsNotNone(col)
        self.assertGreater(col.count(), 2000)


class TheorySearch(unittest.TestCase):
    def test_deckbuilding_search_returns_theory(self):
        out = run(advisor_app.deckbuilding_search("how many lands should a commander deck run", 3))
        self.assertTrue(out.startswith("**Deckbuilding theory for:**"), out[:300])

    def test_every_source_is_in_the_corpus(self):
        col = run(advisor_app.get_theory_collection_async())
        self.assertIsNotNone(col)
        for s in SOURCES:
            with self.subTest(source=s["name"]):
                got = col.get(where={"source": s["name"]}, limit=1)
                self.assertTrue(got["ids"], f"no chunks for {s['name']!r} - run theory_ingestion.py")


class SystemPrompt(unittest.TestCase):
    MUST_HAVE = [
        "# COLOR IDENTITY",
        "# BRACKET DISCIPLINE",
        "# RULES INTERACTIONS",
        "THE COMMAND ZONE",
        "NEVER pitch a tutor",  # tutors don't find the commander
        "DOUBLING ONLY HELPS EFFECTS THAT STACK",  # Cyberdrive Awakener + Panharmonicon
        "SETTING P/T DOESN'T ERASE BUFFS",  # layer 7b before 7c
        "# SYSTEMS & OVERLAP",  # coverage over slot quotas
        "COUNT COVERAGE, NOT SLOTS",
        "RANGE OF OUTCOMES",  # the player's card-inclusion questions (best / common / worst / EV)
        "RATTLESNAKE",
        "# JUSTIFYING RECOMMENDATIONS",  # cite the deck's own evidence, compare against competitors
        "WHY THIS CARD AND NOT THE OTHERS",
        "commander tax",
        "# COMPANIONS",
        "# RULEBREAKER COMMANDERS",
    ]

    def test_both_variants_carry_the_rules(self):
        for name in ("SYSTEM_PROMPT", "SYSTEM_PROMPT_V2"):
            prompt = getattr(advisor_app, name)
            for marker in self.MUST_HAVE:
                with self.subTest(prompt=name, marker=marker):
                    self.assertIn(marker, prompt)

    def test_v2_reuses_every_knowledge_section(self):
        import prompt_v2
        for head in prompt_v2.KNOWLEDGE + prompt_v2.MECHANICS:
            with self.subTest(section=head):
                self.assertIn(head, advisor_app.SYSTEM_PROMPT_V2)


class Rulebreakers(unittest.TestCase):
    def test_is_rulebreaker(self):
        self.assertTrue(rulebreakers.is_rulebreaker("Grizzlegom, Hurloon Hero"))
        self.assertTrue(rulebreakers.is_rulebreaker("valko indorian"))
        self.assertFalse(rulebreakers.is_rulebreaker("Atraxa, Praetors' Voice"))
        self.assertFalse(rulebreakers.is_rulebreaker(""))


def _card(name, type_line, oracle="", mana_cost=""):
    return {"name": name, "type_line": type_line, "oracle_text": oracle, "mana_cost": mana_cost}


class Companions(unittest.TestCase):
    def test_lutri_is_banned_as_companion(self):
        r = companions.check("Lutri, the Spellchaser", [])
        self.assertFalse(r["ok"])
        self.assertIn("banned", r["note"])

    def test_yorion_needs_no_max_commander(self):
        r = companions.check("Yorion, Sky Nomad", [(_card("Atraxa", "Legendary Creature"), 1)], {"atraxa"})
        self.assertFalse(r["ok"])

    def test_not_a_companion(self):
        self.assertFalse(companions.check("Sol Ring", [])["ok"])


class RulesHooks(unittest.TestCase):
    """The deck context attaches the exact rules for tricky interactions (doubling, layer 7, copies,
    entering attacking) - patterns must keep matching real Oracle text, and the rule text must
    come out of the corpus."""
    DETAILS = "\n".join([
        "[C] Panharmonicon {4} - Artifact: If an artifact or creature entering causes a triggered ability of a permanent you control to trigger, that ability triggers an additional time.",
        "[U] Cyberdrive Awakener {5}{U} - Artifact Creature — Construct [4/4]: Flying When this creature enters, each noncreature artifact you control becomes a 4/4 artifact creature until end of turn.",
        "[W] Humility [GAME CHANGER] {2}{W}{W} - Enchantment: All creatures lose all abilities and have base power and toughness 1/1.",
        "[R] Twinflame {1}{R} - Sorcery: Choose any number of target creatures you control. For each of them, create a token that's a copy of that creature, except it has haste.",
        "[W] Adeline, Resplendent Cathar {1}{W}{W} - Legendary Creature — Human Knight [*/4]: Whenever you attack, for each opponent, create a 1/1 white Human creature token that's tapped and attacking that player.",
        "[C] Sol Ring {1} - Artifact: {T}: Add {C}{C}.",
    ])

    def test_patterns(self):
        found = {h["key"]: names for h, names in rules_hooks.matches(self.DETAILS)}
        self.assertEqual(found.get("doubling"), ["Panharmonicon"])
        self.assertEqual(found.get("set_pt"), ["Cyberdrive Awakener", "Humility"])
        self.assertEqual(found.get("copy"), ["Twinflame"])
        self.assertEqual(found.get("enters_attacking"), ["Adeline, Resplendent Cathar"])

    def test_deck_block_has_rule_text(self):
        col = asyncio.run(mtg_tools.get_rules_collection_async())
        block = rules_hooks.deck_block(self.DETAILS, col)
        for n in ("603.2d", "613.4b", "613.4c", "704.5j", "508.4"):
            self.assertRegex(block, rf"CR {re.escape(n)}: \S", f"rule {n} text missing from the deck block")

    def test_get_card_notes(self):
        notes = rules_hooks.tool_notes("**Cyberdrive Awakener** {5}{U}\n*Artifact Creature*\nWhen this creature "
                                       "enters, each noncreature artifact you control becomes a 4/4 artifact creature.")
        self.assertIn("idempotent", notes)
        self.assertEqual(rules_hooks.tool_notes("**Sol Ring** {1}\n{T}: Add {C}{C}."), "")


class DeckAnalysisBlock(unittest.TestCase):
    """The stored card-lab analysis reaches the advisor's deck context, and says when the list drifted."""
    def setUp(self):
        import deck_analysis
        self.da = deck_analysis
        self._dir = deck_analysis.DIR
        deck_analysis.DIR = Path(tempfile.mkdtemp())
        deck_analysis.save({
            "commanders": ["Test Commander"], "bracket": 3, "deck": ["sol ring", "ashnod's altar"],
            "role": {"role": "support", "evidence": "x", "covers": [], "swaps": []}, "engine": "loop",
            "does_not_affect": [], "thesis": {"name": "T", "win": "w"},
            "peak": {"summary": "s", "engine_turn": 4, "win_turn": 7}, "lines": [], "cards_seen": [11, 19],
            "classes": [{"key": "outlets", "description": "d", "count": 1, "target": 3, "members": ["ashnod's altar"]}],
            "plan_corrections": [],
            "cards": [{"name": "Ashnod's Altar", "in_deck": True, "verdict": "strong", "is_land": False,
                       "job_class": "outlets", "ev": 7.0, "p_floor": 1.0, "p_ceiling": 0.1, "jobs": ["outlet"],
                       "needs": [], "best": "b", "usual": "u", "worst": "w", "why": "y", "competes_with": []}]})

    def tearDown(self):
        self.da.DIR = self._dir

    def test_no_analysis_no_block(self):
        self.assertEqual(self.da.context_lines({"commander": ["Someone Else"], "bracket": 3, "cards": []}), [])

    def test_block_and_drift(self):
        deck = {"commander": ["Test Commander"], "bracket": 3,
                "cards": [{"name": "Sol Ring"}, {"name": "Ashnod's Altar"}, {"name": "Swamp"}]}
        block = "\n".join(self.da.context_lines(deck))
        self.assertIn("# DECK ANALYSIS", block)
        self.assertIn("outlets 1/3 THIN", block)
        self.assertNotIn("earlier version", block)  # basics never count as drift
        deck["cards"][0] = {"name": "Mind Stone"}
        self.assertIn("earlier version", "\n".join(self.da.context_lines(deck)))


class DeckInsight(unittest.TestCase):
    """The computed analysis: jobs counted from card facts with speed / scope limits, odds, the block."""
    def test_counting(self):
        import deck_insight as di
        F = lambda tag, scope="any", speed="instant", cost="free", rep=True: {  # noqa: E731
            "tag": tag, "scope": scope, "speed": speed, "cost": cost, "repeatable": rep}
        facts = {
            "krark-clan ironworks": {"facts": [F("sac_outlet", "artifact")], "needs": [
                {"tag": "fodder", "scope": "artifact", "count": 1}], "summary": "s"},
            "ashnod's altar": {"facts": [F("sac_outlet", "creature")], "needs": [], "summary": "s"},
            "evereth": {"facts": [F("sac_outlet", "any", speed="sorcery")], "needs": [], "summary": "s"},
            "ichor wellspring": {"facts": [F("fodder", "artifact", "trigger", "mana", False)], "needs": [],
                                 "summary": "s"},
            "gut": {"facts": [F("sac_outlet", "any", "trigger")], "needs": [], "summary": "s"},
            "giant growth": {"facts": [], "needs": [], "summary": "s"},
        }
        card = lambda n, t="Artifact": {"name": n, "type_line": t, "cmc": 2}  # noqa: E731
        deck = [card(n) for n in ("Krark-Clan Ironworks", "Ashnod's Altar", "Evereth", "Ichor Wellspring")] \
            + [card("Giant Growth", "Instant")]
        plan = {"role": {"role": "amplifier", "evidence": "e", "covers": []}, "engine": "loop", "traps": [],
                "plan": {"name": "P", "win": "w", "engine_turn": 4, "win_turn": 7},
                "jobs": [{"key": "instant_artifact_outlets", "description": "d", "target": 3, "also": [], "except": [],
                          "match": [{"tag": "sac_outlet", "scope": "artifact", "speeds": ["instant"],
                                     "repeatable_only": False, "free_only": True}]},
                         {"key": "artifact_fodder", "description": "d", "target": 10, "also": [], "except": [],
                          "match": [{"tag": "fodder", "scope": "artifact", "speeds": [], "repeatable_only": False,
                                     "free_only": False}]}],
                "lines": [{"key": "line_0", "name": "KCI loop", "needs": [
                    {"kind": "card", "name": "Krark-Clan Ironworks", "count": 1},
                    {"kind": "job", "name": "artifact_fodder", "count": 1}]}]}
        out = di.compute(plan, [card("Gut", "Legendary Creature")], deck, facts)
        # Ashnod's (creature-only) and Evereth (sorcery speed) don't count as instant artifact outlets
        self.assertEqual(out["members"]["instant_artifact_outlets"], ["krark-clan ironworks"])
        rows = {c["name"]: c for c in out["cards"]}
        self.assertEqual(rows["Giant Growth"]["jobs"], [])
        self.assertIn("KCI loop", rows["Krark-Clan Ironworks"]["lines"])
        self.assertLess(rows["Krark-Clan Ironworks"]["p_works"], 1.0)  # 1 artifact fodder in the list
        self.assertTrue(0 < out["lines"][0]["odds"] < 1)
        a = {"role": plan["role"], "engine": "loop", "traps": [], "plan": plan["plan"], "lines": out["lines"],
             "seen": out["seen"], "cmd_jobs": out["cmd_jobs"], "cards": out["cards"],
             "jobs": [{**j, "count": out["counts"][j["key"]], "members": out["members"][j["key"]]} for j in plan["jobs"]]}
        block = "\n".join(di.context_lines(a))
        self.assertIn("instant_artifact_outlets 1/3 THIN", block)
        self.assertIn("Giant Growth", block.split("LIGHTEST CARDS")[1])


class JobCheckAndTopUp(unittest.TestCase):
    """The card sort places each nonland card in the jobs its text does (basics included) and only sorts
    cards no sort has seen; the fact top-up judges cached cards only for the tags added since, and keeps
    their other facts. Model calls stubbed."""
    F = staticmethod(lambda tag: {"tag": tag, "scope": "any", "speed": "trigger", "cost": "free", "repeatable": True})

    def setUp(self):
        import deck_insight as di
        self.di, self._old = di, di._ask_sort
        F = self.F
        self.facts = {"puppet master": {"facts": [F("attack_payoff")]}, "ingris": {"facts": [F("attack_payoff")]},
                      "master of barbs": {"facts": []}, "heroic intervention": {"facts": []},
                      "animate dead": {"facts": []}, "reanimate": {"facts": []}}
        self.deck = [{"name": n, "type_line": "Creature", "oracle_text": "x"} for n in
                     ("Puppet Master", "Ingris", "Master of Barbs", "Heroic Intervention", "Animate Dead", "Reanimate")]
        self.deck.append({"name": "Forest", "type_line": "Basic Land — Forest", "oracle_text": ""})
        self.plan = {"plan": {"name": "P", "win": "w", "engine_turn": 4}, "engine": "e", "lines": [],
                     "jobs": [{"key": "attack_drain", "description": "damage on attack", "kind": "skill", "needed_by": 4,
                               "also": [], "except": [], "match": [{"tag": "attack_payoff", "scope": "any", "speeds": [],
                                                                    "repeatable_only": False, "free_only": False}]}]}
        self.prompts = []

    def tearDown(self):
        self.di._ask_sort = self._old

    def answer(self, cards, new_jobs=()):
        def ask(prompt):
            self.prompts.append(prompt)
            return {"cards": cards, "new_jobs": list(new_jobs)}, 0.01
        self.di._ask_sort = ask

    def test_sort_places_cards_and_adds_a_missed_job(self):
        di = self.di
        self.answer([{"name": "Puppet Master", "jobs": ["ramp"]}, {"name": "Ingris", "jobs": ["attack_drain", "bogus"]},
                     {"name": "Master of Barbs", "jobs": ["attack_drain"]},
                     {"name": "Heroic Intervention", "jobs": ["protection"]},
                     {"name": "Animate Dead", "jobs": ["recursion"]}, {"name": "Reanimate", "jobs": ["recursion"]}],
                    [{"key": "Recursion", "description": "brings cards back"}])
        out, cost = di.sort_cards(self.plan, [], self.deck, self.facts, log=lambda m: None)
        self.assertNotIn("Forest", self.prompts[0])  # lands are never sorted
        self.assertEqual(out["placed"]["ingris"], ["attack_drain"])  # unknown keys dropped
        self.assertIn("recursion", [j["key"] for j in out["jobs"]])
        a = di.compute(di.core_keys(out), [], self.deck, self.facts)
        m = a["members"]
        self.assertEqual(set(m["attack_drain"]), {"ingris", "master of barbs"})  # the filter's misfit is out
        self.assertEqual(m["ramp"], ["puppet master"])
        self.assertEqual(set(m["recursion"]), {"animate dead", "reanimate"})
        inter = next(j for j in a["jobs"] if j["key"] == "interaction")
        self.assertEqual(inter["parts"]["protection"], ["Heroic Intervention"])
        self.assertEqual(m["interaction"], ["heroic intervention"])

    def test_only_added_cards_are_sorted_and_skipped_ones_keep_their_guess(self):
        di = self.di
        plan = {**self.plan, "placed": {n: [] for n in ("ingris", "master of barbs", "heroic intervention",
                                                         "animate dead", "reanimate")}}
        self.answer([])  # the answer skips the one card it was asked about
        out, _ = di.sort_cards(plan, [], self.deck, self.facts, log=lambda m: None)
        self.assertIn("Puppet Master", self.prompts[0])
        self.assertNotIn("Ingris -", self.prompts[0])
        self.assertIn("attack_drain", out["placed"]["puppet master"])  # its tag-based guess
        again, cost = di.sort_cards(out, [], self.deck, self.facts, log=lambda m: None)
        self.assertEqual((len(self.prompts), cost), (1, 0.0))  # nothing left to sort: no call

    def test_top_up_adds_only_new_tags(self):
        import card_facts as cf
        F = lambda tag: {"tag": tag, "scope": "any", "speed": "trigger", "cost": "free", "repeatable": True}  # noqa: E731
        old_cache, old_ask, old_save = cf._cache, cf._ask, cf._save
        cf._cache = {"kardur": {"facts": [F("stax")], "needs": [], "summary": "s", "v": 2},
                     "fresh": {"facts": [], "needs": [], "summary": "s", "v": cf.VERSION}}
        seen = []
        cf._ask = lambda prompt, model=cf.MODEL, schema=None: (seen.append(prompt), [{"name": "Kardur", "facts": [F("goad"), F("stax")]}])[1]
        cf._save = lambda: None
        try:
            cf._top_up([{"name": "Kardur", "type_line": "Creature"}, {"name": "Fresh", "type_line": "Creature"}], log=lambda m: None)
            got = cf._cache["kardur"]
        finally:
            cf._cache, cf._ask, cf._save = old_cache, old_ask, old_save
        self.assertEqual(len(seen), 1)
        self.assertNotIn("Fresh", seen[0])
        self.assertEqual(sorted(f["tag"] for f in got["facts"]), ["goad", "stax"])  # old stax kept, stray stax dropped
        self.assertEqual(got["v"], cf.VERSION)


class AdvisorSeesJobOverrides(unittest.TestCase):
    """The advisor's DECK ANALYSIS counts the player's job overrides, the way the deck panel does."""
    def test_overrides_reach_the_block(self):
        import deck_insight as di
        row = lambda n, jobs: {"name": n, "jobs": jobs, "lines": [], "thin_jobs": [], "sole_jobs": [],  # noqa: E731
                               "surplus": False, "competes_with": [], "p_works": 1.0, "needs": [], "summary": "",
                               "facts": "", "mv": 2, "is_land": False, "needs_unclear": [], "cmdr_synergy": []}
        a = {"kind": "insight", "role": {"role": "engine", "evidence": "e", "covers": []}, "engine": "e",
             "traps": [], "plan": {"name": "P", "win": "w", "engine_turn": 4, "win_turn": 7},
             "jobs": [{"key": "ramp", "description": "d", "target": 9, "count": 1, "members": ["mind stone"]},
                      {"key": "fodder", "description": "d", "target": 6, "count": 2, "members": ["chromatic star", "mind stone"]}],
             "cards": [row("Mind Stone", ["fodder", "ramp"]), row("Chromatic Star", ["fodder"]), row("Sol Ring", [])],
             "lines": [], "seen": [11, 14], "cmd_jobs": [], "n_cards": 99, "drift": {"added": [], "removed": []}}
        deck = {"cards": [{"name": "Chromatic Star", "job": ["ramp", "fodder"]}, {"name": "Sol Ring", "role": "Ramp"},
                          {"name": "Mind Stone", "job": "__none"}, {"name": "Swamp", "job": ["ramp"]}]}
        b = advisor_app._with_overrides(deck, a)
        counts = {j["key"]: j["count"] for j in b["jobs"]}
        self.assertEqual(counts, {"ramp": 2, "fodder": 1})
        rows = {c["name"]: c["jobs"] for c in b["cards"]}
        self.assertEqual(rows, {"Mind Stone": [], "Chromatic Star": ["fodder", "ramp"], "Sol Ring": ["ramp"]})
        self.assertIn("ramp 2/9", "\n".join(di.context_lines(b)))
        self.assertEqual(a["jobs"][0]["count"], 1)  # the cached analysis is untouched


class DeckInsightFixes(unittest.TestCase):
    """The Dina-test fixes: no plan for near-empty lists, plan reuse while a list grows, colour identity in
    the plan prompt, needs that basics / creature cards meet, mistagged needs, broad 'plan lines',
    the cheap-fodder job, and commander synergies kept out of the cut leads. Stub facts, no network."""
    F = staticmethod(lambda tag, scope="any", speed="static", cost="free", rep=True: {
        "tag": tag, "scope": scope, "speed": speed, "cost": cost, "repeatable": rep})

    def setUp(self):
        import deck_insight
        self.di = deck_insight
        self._dir, self._ask, self._get = deck_insight.DIR, deck_insight._ask, deck_insight.cf.get
        deck_insight.DIR = Path(tempfile.mkdtemp())

        def no_model(*a, **k):
            raise AssertionError("no model call expected")
        deck_insight._ask = no_model
        self._sort = deck_insight._ask_sort
        deck_insight._ask_sort = no_model  # a failed sort leaves the plan as is
        deck_insight.cf.get = lambda cards, log=None: {}

    def tearDown(self):
        self.di.DIR, self.di._ask, self.di.cf.get = self._dir, self._ask, self._get
        self.di._ask_sort = self._sort

    @staticmethod
    def card(name, type_line="Creature — Elf", cmc=2, oracle="", power=None, ci=("G",)):
        c = {"name": name, "type_line": type_line, "cmc": cmc, "oracle_text": oracle, "color_identity": list(ci)}
        if power is not None:
            c["power"], c["toughness"] = str(power), "1"
        return c

    def plan(self, **kw):
        p = {"role": {"role": "amplifier", "evidence": "e", "covers": []}, "engine": "e", "traps": [],
             "plan": {"name": "P", "win": "w", "engine_turn": 4, "win_turn": 7}, "jobs": [], "lines": []}
        p.update(kw)
        return p

    @staticmethod
    def job(key, tag, scope="any", target=4, also=()):
        return {"key": key, "description": "d", "target": target, "also": list(also), "except": [],
                "match": [{"tag": tag, "scope": scope, "speeds": [], "repeatable_only": False, "free_only": False}]}

    def test_small_list_skips_the_plan(self):
        cmdr = [self.card("Dina, Essence Brewer", "Legendary Creature — Elf", ci=("B", "G"))]
        deck = [self.card(f"Card {i}") for i in range(25)] + [self.card("Forest", "Basic Land — Forest")] * 10
        a = self.di.analyze(cmdr, deck, bracket=3, log=lambda m: None)
        self.assertTrue(a["skipped"])
        self.assertEqual(a["cost"], 0.0)
        block = "\n".join(self.di.context_lines(a))
        self.assertIn("not computed yet", block)
        self.assertNotIn("LIGHTEST", block)

    def test_reuse_while_growing(self):
        old = {f"c{i}" for i in range(30)}
        self.assertTrue(self.di._reuse_ok(old | {f"n{i}" for i in range(10)}, old, 70, 60)[0])  # 40 contain 30
        grown, why = self.di._reuse_ok(old | {f"n{i}" for i in range(20)}, old, 80, 60)
        self.assertFalse(grown, why)  # 50 nonbasic vs 30 analysed: > 1.5x, re-plan
        self.assertIn("grew", why)
        more = old | {f"n{i}" for i in range(10)}
        self.assertFalse(self.di._reuse_ok(more, old, 99, 70)[0])  # crossed from <80 to a full list
        self.assertTrue(self.di._reuse_ok(more, old, 99, None)[0])  # old plans without n_cards
        self.assertTrue(self.di._reuse_ok(old | {"x"}, old, 99, 70)[0])  # only basics added: same plan
        edited = (old - {"c0", "c1", "c2"}) | {"e1", "e2", "e3"}
        ok, why = self.di._reuse_ok(edited, old, 99, 99)
        self.assertTrue(ok)
        self.assertIn("similar", why)
        self.assertFalse(self.di._reuse_ok({f"z{i}" for i in range(30)}, old, 99, 99)[0])

    def test_find_plan_by_containment_and_identity_in_prompt(self):
        import json as _json
        cmdr = [self.card("Dina, Essence Brewer", "Legendary Creature — Elf", ci=("B", "G"))]
        deck = [self.card(f"Card {i}") for i in range(45)] + [self.card("Forest", "Basic Land — Forest")] * 10
        names = sorted({c["name"].lower() for c in deck[:30]})
        stored = {**self.plan(), "commanders": ["Dina, Essence Brewer"], "bracket": 3, "theme": "", "deck": names,
                  "n_cards": 30, "made": "then"}
        (self.di.DIR / "dina-essence-brewer-b3-old.json").write_text(_json.dumps(stored), encoding="utf-8")
        notes = []
        a = self.di.analyze(cmdr, deck, bracket=3, log=notes.append)  # 30 analysed, all still in the 45
        self.assertTrue(a["plan_reused"])
        self.assertIn("contained", a["plan_note"])
        # a fresh list for other commanders makes a plan, and the prompt carries the colour identity
        seen = {}

        def fake_ask(prompt):
            seen["prompt"] = prompt
            return self.plan(), 0.0
        self.di._ask = fake_ask
        other = [self.card("Someone Else", "Legendary Creature — Elf", ci=("B", "G"))]
        a = self.di.analyze(other, deck, bracket=3, log=lambda m: None)
        self.assertIn("new plan", a["plan_note"])
        self.assertIn("COLOR IDENTITY: BG (black, green only)", seen["prompt"])
        self.assertIn("10 basic lands", seen["prompt"])  # copies of a basic count

    def test_needs_basics_creatures_and_mistags(self):
        F = self.F
        facts = {
            "utopia sprawl": {"facts": [F("ramp_land", "land")], "summary": "s",
                              "needs": [{"tag": "fixing", "scope": "land", "count": 1}]},
            "germination practicum": {"facts": [F("counters_payoff", "creature")], "summary": "s",
                                      "needs": [{"tag": "creature_tokens", "scope": "creature", "count": 2}]},
            "aetherflux reservoir": {"facts": [F("lifegain"), F("cast_payoff")], "summary": "s",
                                     "needs": [{"tag": "cast_payoff", "scope": "any", "count": 1}]},
        }
        deck = [self.card("Utopia Sprawl", "Enchantment — Aura", 1, "Enchant Forest\nWhenever enchanted Forest is "
                          "tapped for mana, its controller adds an additional one mana."),
                self.card("Germination Practicum", "Sorcery", 5),
                self.card("Aetherflux Reservoir", "Artifact", 4)] \
            + [self.card("Forest", "Basic Land — Forest", 0)] * 20 + [self.card("Swamp", "Basic Land — Swamp", 0)] * 15 \
            + [self.card(f"Bear {i}") for i in range(20)] + [self.card("Bear 1")]
        out = self.di.compute(self.plan(jobs=[self.job("ramp", "ramp_land")]), [self.card("C", "Legendary Enchantment")],
                              deck, facts)
        rows = {c["name"]: c for c in out["cards"]}
        self.assertIn("(20 in list)", rows["Utopia Sprawl"]["needs"][0])  # the 20 Forests, not the Swamps
        self.assertGreater(rows["Utopia Sprawl"]["p_works"], 0.8)
        self.assertIn("(21 in list)", rows["Germination Practicum"]["needs"][0])  # creature cards are bodies too
        self.assertGreater(rows["Germination Practicum"]["p_works"], 0.5)
        self.assertEqual(rows["Aetherflux Reservoir"]["needs_unclear"], ["cast_payoff"])
        self.assertEqual(rows["Aetherflux Reservoir"]["p_works"], 1.0)
        self.assertIn("need unclear", rows["Aetherflux Reservoir"]["needs"][0])
        self.assertEqual(len([c for c in out["cards"] if c["name"] == "Bear 1"]), 1)

    def test_plan_lines_fodder_job_and_commander_synergy(self):
        F = self.F
        facts = {
            "dina, essence brewer": {"facts": [F("sac_outlet", "creature", "instant", "mana"),
                                               F("counters_payoff", "creature", "instant", "mana")],
                                     "needs": [], "summary": "s"},
            "jarad": {"facts": [F("sac_outlet", "creature", "instant", "mana")], "needs": [], "summary": "s"},
            "terrasymbiosis": {"facts": [F("draw_engine", "creature", "trigger")], "summary": "draws X",
                               "needs": [{"tag": "counters_payoff", "scope": "creature", "count": 2}]},
            "odd payoff": {"facts": [F("drain")], "needs": [], "summary": "s"},
        }
        for i in range(6):
            facts[f"gainer {i}"] = {"facts": [F("lifegain")], "needs": [], "summary": "s"}
        deck = [self.card("Jarad", "Legendary Creature — Zombie", 4, power=2),
                self.card("Terrasymbiosis", "Enchantment", 3),
                self.card("Odd Payoff", "Enchantment", 6),
                self.card("Monoist Sentry", "Artifact Creature — Construct", 1, power=4)] \
            + [self.card(f"Gainer {i}", "Instant", 2) for i in range(6)] \
            + [self.card("Forest", "Basic Land — Forest", 0)] * 30
        plan = self.plan(
            jobs=[self.job("outlets", "sac_outlet", "creature"), self.job("lifegain_sources", "lifegain"),
                  self.job("card_flow", "draw_engine", target=2), self.job("drain", "drain", target=1)],
            lines=[{"key": "l1", "name": "Lifegain drain loop", "needs": [{"kind": "job", "name": "lifegain_sources",
                                                                          "count": 2}]},
                   {"key": "l2", "name": "Jarad fling", "needs": [{"kind": "card", "name": "Jarad", "count": 1}]}],
            commander_synergies=[{"card": "Odd Payoff", "why": "drains for each counter Dina places"}])
        cmdr = [self.card("Dina, Essence Brewer", "Legendary Creature — Elf", 3, power=2, ci=("B", "G"))]
        out = self.di.compute(plan, cmdr, deck, facts)
        kinds = {ln["name"]: ln["kind"] for ln in out["lines"]}
        self.assertEqual(kinds, {"Lifegain drain loop": "plan", "Jarad fling": "combo"})
        self.assertIn("cheap_fodder", out["members"])  # the deck sacrifices creatures and named no fodder job
        self.assertIn("monoist sentry", out["members"]["cheap_fodder"])
        rows = {c["name"]: c for c in out["cards"]}
        self.assertTrue(rows["Terrasymbiosis"]["cmdr_synergy"])  # its need is met by Dina's counters
        self.assertTrue(rows["Odd Payoff"]["cmdr_synergy"])  # named by the plan
        self.assertFalse(rows["Jarad"]["cmdr_synergy"])
        a = {"role": plan["role"], "engine": "e", "traps": [], "plan": plan["plan"], "lines": out["lines"],
             "seen": out["seen"], "cmd_jobs": out["cmd_jobs"], "cards": out["cards"],
             "jobs": [{**j, "count": out["counts"][j["key"]], "members": out["members"][j["key"]]}
                      for j in out["jobs"]]}
        block = "\n".join(self.di.context_lines(a))
        core, weak = block.split("LIGHTEST CARDS")
        self.assertIn("Terrasymbiosis", core)
        self.assertIn("COMMANDER SYNERGY", core)
        self.assertNotIn("Terrasymbiosis", weak)
        self.assertNotIn("Odd Payoff", weak)
        self.assertEqual(rows["Monoist Sentry"]["jobs"], ["cheap_fodder"])
        self.assertIn("Plan lines", block)
        win = [ln for ln in block.splitlines() if ln.startswith("Winning lines")][0]
        self.assertIn("Jarad fling", win)
        self.assertNotIn("Lifegain drain loop", win)


class BuilderMode(unittest.TestCase):
    """Builder mode is the default; the AI password unlocks the advisor per account, and going
    back to builder is free."""

    def test_switch(self):
        from starlette.testclient import TestClient
        c = TestClient(advisor_app.app, base_url="https://testserver")  # the session cookie is Secure
        r = c.post("/login", data={"username": "regtest", "password": "regtest-pass"}, follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        advisor_app._login_fails.clear()
        self.assertTrue(c.get("/me").json()["builder"])
        self.assertIn('data-builder="1"', c.get("/").text)  # the page paints in the account's mode
        self.assertEqual(c.post("/chat", json={"message": "hi"}).status_code, 403)
        self.assertEqual(c.post("/me/profile/learn").status_code, 403)
        self.assertEqual(c.post("/me/builder", json={"on": False, "password": "nope"}).status_code, 403)
        self.assertTrue(c.get("/me").json()["builder"])
        self.assertFalse(c.post("/me/builder", json={"on": False, "password": "regtest-ai"}).json()["builder"])
        self.assertFalse(c.get("/me").json()["builder"])
        self.assertIn('data-builder="0"', c.get("/").text)
        self.assertNotEqual(c.post("/me/profile/learn").status_code, 403)
        self.assertTrue(c.post("/me/builder", json={"on": True}).json()["builder"])
        self.assertTrue(c.get("/me").json()["builder"])
        advisor_app._login_fails.clear()


class BackendFixesDina(unittest.TestCase):
    """Fixes from the Dina test (lab_reports/FIXES-dina-test.md): the profile learner never slices
    the profile, the colour check is time-bounded, the advisor knows the Goldfish report."""

    def setUp(self):
        from types import SimpleNamespace as NS
        self.NS = NS
        self.logs = []
        self._log, self._aclient = advisor_app.log_activity, advisor_app.aclient
        advisor_app.log_activity = self.logs.append

    def tearDown(self):
        advisor_app.log_activity, advisor_app.aclient = self._log, self._aclient

    def _stub_learner(self, outputs):
        NS, calls = self.NS, []

        async def create(**kw):
            calls.append(kw)
            text = outputs[min(len(calls), len(outputs)) - 1]
            return NS(content=[NS(type="text", text=text)], stop_reason="end_turn",
                      usage=NS(input_tokens=100, output_tokens=50))
        advisor_app.aclient = NS(messages=NS(create=create))
        return calls

    HISTORY = [{"role": "user", "text": "I always run 38 lands."}, {"role": "assistant", "text": "Noted."},
               {"role": "user", "text": "Decided on those - accepted 5, rejected 5."},
               {"role": "assistant", "text": "Ok."}]

    def _seed(self, user, text):
        advisor_app._save_profile(user, {"text": text, "notes": [], "learn": True, "learned": {}})

    def test_overshoot_retries_compress_and_never_slices(self):
        user = "regtest-learn-a"
        self._seed(user, "## Likes\n- Old profile.")
        cap = advisor_app.PROFILE_MAX_CHARS
        good = "## Deckbuilding habits\n- Runs 38 lands. " + "x" * (cap - 200) + " end."
        calls = self._stub_learner(["y" * (cap + 700), good])
        self.assertTrue(run(advisor_app._learn_profile(user, "sid-aaaaaaaa", self.HISTORY, None)))
        self.assertEqual(len(calls), 2)
        self.assertIn("over the", calls[1]["messages"][-1]["content"])  # the compress request
        prof = advisor_app._load_profile(user)
        self.assertEqual(prof["text"], good)
        self.assertEqual(prof["learned"]["sid-aaaaaaaa"], len(self.HISTORY))

    def test_still_over_keeps_previous_text(self):
        user = "regtest-learn-b"
        old = "## Likes\n- Pet card: Sol Ring. Complete sentence."
        self._seed(user, old)
        calls = self._stub_learner(["z" * (advisor_app.PROFILE_MAX_CHARS + 50)])
        run(advisor_app._learn_profile(user, "sid-bbbbbbbb", self.HISTORY, None))
        self.assertEqual(len(calls), 2)
        prof = advisor_app._load_profile(user)
        self.assertEqual(prof["text"], old)  # whole, not cut
        self.assertEqual(prof["learned"]["sid-bbbbbbbb"], len(self.HISTORY))  # no re-bill every message
        self.assertTrue(any("KEPT previous text" in s for s in self.logs), self.logs)

    def test_existing_profile_passed_whole(self):
        user = "regtest-learn-c"
        long_old = "## Decks\n- " + "w" * (advisor_app.PROFILE_MAX_CHARS + 2000) + " TAIL"
        self._seed(user, long_old)
        calls = self._stub_learner(["## Decks\n- short."])
        run(advisor_app._learn_profile(user, "sid-cccccccc", self.HISTORY, None))
        self.assertIn(long_old, calls[0]["messages"][0]["content"])

    def test_auto_decision_messages_annotated(self):
        ex = advisor_app._learn_excerpt(self.HISTORY + [
            {"role": "user", "text": "Done deciding - accepted 2, maybe 1, rejected 0. Take my decisions and reasons "
                                     "into account and keep going."}], 0, None)
        self.assertNotIn("Decided on those", ex)
        self.assertNotIn("Done deciding", ex)
        self.assertEqual(ex.count("[auto:"), 2)
        self.assertIn("I always run 38 lands.", ex)
        self.assertIsNone(advisor_app._AUTO_DECISION_RE.match("Decided on those - accepted 5, rejected 5. But why?"))

    def test_color_check_is_time_bounded(self):
        orig = advisor_app._batch_resolve

        async def slow(names):
            await asyncio.sleep(3)
        advisor_app._batch_resolve = slow
        try:
            async def go():
                t = asyncio.get_running_loop().time()
                await advisor_app._resolve_for_check(["Zzz Unknown Card"], timeout=0.2)
                return asyncio.get_running_loop().time() - t
            self.assertLess(run(go()), 1.0)
            self.assertTrue(any("unchecked" in s for s in self.logs), self.logs)
        finally:
            advisor_app._batch_resolve = orig

    def test_color_check_unresolved_names_unchecked(self):
        orig = advisor_app._batch_resolve

        async def fake(names):
            advisor_app.CARD_IMG_CACHE["regtest bolt"] = {"name": "Regtest Bolt", "color_identity": ["R"]}
        advisor_app._batch_resolve = fake
        try:
            off = run(advisor_app._check_off_color("Try [[Regtest Bolt]] and [[Regtest Mystery]].", "G"))
            self.assertEqual([o["name"] for o in off], ["Regtest Bolt"])
        finally:
            advisor_app._batch_resolve = orig
            advisor_app.CARD_IMG_CACHE.pop("regtest bolt", None)

    def test_color_check_skips_scryfall_lockout(self):
        orig, called = advisor_app._batch_resolve, []

        async def fake(names):
            called.append(names)
        advisor_app._batch_resolve = fake
        try:
            async def go():
                mtg_tools._scryfall_blocked_until = asyncio.get_running_loop().time() + 50
                await advisor_app._resolve_for_check(["Regtest Locked"])
            run(go())
            self.assertEqual(called, [])
        finally:
            advisor_app._batch_resolve = orig
            mtg_tools._scryfall_blocked_until = 0.0

    def test_failed_collection_skips_fuzzy_storm(self):
        import httpx
        orig_client, orig_resolve, fuzzed = advisor_app.scryfall_client, advisor_app._resolve_card, []

        class Down:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, *a, **kw):
                raise httpx.ConnectError("down")

        async def resolve(n):
            fuzzed.append(n)
        advisor_app.scryfall_client = lambda **kw: Down()
        advisor_app._resolve_card = resolve
        try:
            run(advisor_app._batch_resolve(["Regtest Down One", "Regtest Down Two"]))
            self.assertEqual(fuzzed, [])
            self.assertNotIn("regtest down one", advisor_app.CARD_IMG_CACHE)  # retried next time
        finally:
            advisor_app.scryfall_client, advisor_app._resolve_card = orig_client, orig_resolve

    def test_v2_prompt_knows_goldfish_report(self):
        p = advisor_app.SYSTEM_PROMPT_V2
        self.assertIn("# GOLDFISH REPORT", p)
        self.assertIn("NO kill turn", p)


if __name__ == "__main__":
    unittest.main(verbosity=2)

