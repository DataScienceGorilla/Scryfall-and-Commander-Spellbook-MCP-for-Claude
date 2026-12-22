# Deployment

## Configuration

Settings come from `.env`; start from [.env.example](../.env.example). Set `ADVISOR_SITE_CODE` or
`ADVISOR_USERS` before exposing the app, because every chat spends API credit.

Private data (accounts, chats, profiles), logs and generated indexes live in the repository root
and are ignored by git.

## Windows

The scripts in `ops/` run the app on a Windows PC. They use `python` from the PATH unless
`ADVISOR_PYTHON` is set.

| Script | What it does |
|---|---|
| `run_advisor.ps1` | Keeps the server and Cloudflare tunnel running, restarting either if it stops |
| `install_autostart.ps1` | Registers the supervisor as a task that starts at logon |
| `deploy.ps1` | Smoke tests, restarts, checks health, and rolls back if that fails |
| `run_weekly_tests.ps1`, `install_weekly_tests.ps1` | Weekly test run, with a notification on failure |

For public access, put `cloudflared.exe` in the repository root. With `ADVISOR_TUNNEL_TOKEN` set it uses
your named tunnel; without it, you get a temporary URL in `advisor_url.txt`.

## Working on the page

`python -m brewbot.web.dev_server` runs a second copy on port 8001 with login off. It serves
`brewbot/web/pages/index.dev.html` if that file exists, and `deploy.ps1` promotes it to `index.html`.

## Docker

`docker-compose.yml` runs the app with a Cloudflare tunnel and publishes no ports. Setup steps are at the
top of the file.

## Search indexes

```bash
python -m brewbot.ingest.rules_ingestion    # rerun after a rules update
pip install -r requirements-extras.txt
python -m brewbot.ingest.theory_ingestion   # optional; downloads video transcripts
```
