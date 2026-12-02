"""One-time OAuth for publishing the explainer episodes.

Run with the lofi archive's venv (it has the Google client libraries):
  "C:/Users/user/Desktop/dev/lofi-shorts-archive/.venv/Scripts/python.exe" publish/yt_auth.py

Needs secrets/client_secret.json (git-ignored). Opens a browser: the channel owner picks the
channel and presses Allow. Stores secrets/token.json and prints which channel it acts as.
Scope youtube.force-ssl: upload, edit metadata and privacy, upload captions.
"""
import sys
from datetime import datetime
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
SECRETS = Path(__file__).resolve().parent.parent / "secrets"
SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]


def main():
    client = SECRETS / "client_secret.json"
    if not client.exists():
        sys.exit(f"missing {client}")
    flow = InstalledAppFlow.from_client_secrets_file(str(client), SCOPES)
    creds = flow.run_local_server(port=0, prompt="select_account consent")
    token = SECRETS / "token.json"
    if token.exists():
        token.rename(token.with_name(f"token.json.bak-{datetime.now():%Y%m%d-%H%M%S}"))
    token.write_text(creds.to_json(), encoding="utf-8")
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    ch = yt.channels().list(part="snippet", mine=True).execute().get("items", [])
    print("OK: token saved;", "channel:", (ch[0]["id"], ch[0]["snippet"]["title"]) if ch else "none")


if __name__ == "__main__":
    main()
