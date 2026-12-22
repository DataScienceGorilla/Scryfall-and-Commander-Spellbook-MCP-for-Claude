"""
Dev instance of the advisor, alongside the live one: port 8001, login off. Serves
pages/index.dev.html (gitignored) if present, so UI work never touches the live page;
ops/deploy.ps1 promotes it to index.html.

    python -m brewbot.web.dev_server
"""
import os

# Set-but-empty so load_dotenv (which never overrides) can't turn the login back on.
os.environ["ADVISOR_PASSWORD"] = ""
os.environ["ADVISOR_USERS"] = ""
os.environ["ADVISOR_SITE_CODE"] = ""  # the sign-up site code turns the login on too
os.environ["ADVISOR_SESSION_SECRET"] = "dev-only"

import uvicorn  # noqa: E402

from brewbot import paths  # noqa: E402
from brewbot.web import app as advisor  # noqa: E402

dev_ui = paths.PAGES / "index.dev.html"
if dev_ui.exists():
    advisor.UI_FILE = dev_ui

if __name__ == "__main__":
    uvicorn.run(advisor.app, host="127.0.0.1", port=8001)
