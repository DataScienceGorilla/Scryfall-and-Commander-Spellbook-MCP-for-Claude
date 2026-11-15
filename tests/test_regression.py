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

if __name__ == "__main__":
    unittest.main(verbosity=2)

