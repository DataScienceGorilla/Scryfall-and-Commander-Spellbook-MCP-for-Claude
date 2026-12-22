"""Where everything on disk lives. Code and its assets are in the package; generated and private
data (all gitignored) sits in the repository root, so it survives code changes and deploys."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent

# shipped with the code
PAGES = PACKAGE / "web" / "pages"
PROMPTS = PACKAGE / "advisor" / "prompts"
PLAYBOOKS = PACKAGE / "advisor" / "playbooks"

# generated or private
RULES_DB = ROOT / "mtg_rules_data"    # Comprehensive Rules search index
THEORY_DB = ROOT / "mtg_theory_data"  # deckbuilding theory search index
CACHE = ROOT / "lab_cache"            # card facts, power grades, deck analyses
ROLE_INDEX = ROOT / "role_index.json"
ACTIVITY_LOG = ROOT / "advisor_activity.log"
