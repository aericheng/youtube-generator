"""Publish explainer episodes to the YouTube channel (token from publish/yt_auth.py).

Run with this folder's venv:  PY=publish/.venv/Scripts/python.exe  (see autopilot/RUNBOOK.md section 5 to rebuild it)

  $PY publish/publish.py whoami
  $PY publish/publish.py hide-old            # dry run: lists public videos that are not our episodes
  $PY publish/publish.py hide-old --apply    # sets them to private (reversible; nothing is deleted)
  $PY publish/publish.py upload --ep s4e02 --video s4/ep02/out/ep02.mp4 --title "..." \
        --desc s4/ep02/description.youtube.txt --srt zh-Hant=s4/ep02/out/ep02.zh.srt --srt en=s4/ep02/out/ep02.en.srt
        [--privacy unlisted]

Every write first checks that the token acts as CHANNEL_ID. Uploaded ids are recorded in publish/published.json,
and an episode already recorded is not uploaded again unless --force.
"""
import argparse
import json
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
TOKEN = ROOT / "secrets" / "token.json"
RECORD = Path(__file__).resolve().parent / "published.json"
CHANNEL_ID = "UCz4Rww8pgZa87S2tqUNhWDQ"   # Ember Tide (the user chose to repurpose it, 2026-12-02)
CAPTION_NAMES = {"zh-Hant": "中文（台灣）", "en": "English"}


def client():
    creds = Credentials.from_authorized_user_file(str(TOKEN))
    if not creds.valid:
        creds.refresh(Request())
        TOKEN.write_text(creds.to_json(), encoding="utf-8")
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    ch = yt.channels().list(part="snippet,contentDetails", mine=True).execute()["items"][0]
    return yt, ch


def checked():
    yt, ch = client()
    if ch["id"] != CHANNEL_ID:
        sys.exit(f"token acts as {ch['id']} ({ch['snippet']['title']}), not {CHANNEL_ID}: stop")
    return yt, ch


def record():
    return json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.exists() else {}


def uploads(yt, ch):
    ids, tok = [], None
    up = ch["contentDetails"]["relatedPlaylists"]["uploads"]
    while True:
        r = yt.playlistItems().list(part="contentDetails", playlistId=up, maxResults=50, pageToken=tok).execute()
        ids += [i["contentDetails"]["videoId"] for i in r["items"]]
        tok = r.get("nextPageToken")
        if not tok:
            break
    out = []
    for k in range(0, len(ids), 50):
        out += yt.videos().list(part="snippet,status", id=",".join(ids[k:k + 50])).execute()["items"]
    return out


def cmd_whoami(a):
    yt, ch = client()
    print(ch["id"], ch["snippet"]["title"], "(expected)" if ch["id"] == CHANNEL_ID else "(NOT the expected channel)")


def cmd_hide_old(a):
    yt, ch = checked()
    ours = {v["video_id"] for v in record().values()}
    todo = [v for v in uploads(yt, ch) if v["id"] not in ours and v["status"]["privacyStatus"] != "private"]
    print(f"{len(todo)} video(s) to set private{'' if a.apply else ' (dry run)'}:")
    for v in todo:
        print(" ", v["id"], v["status"]["privacyStatus"], v["snippet"]["title"][:70])
        if a.apply:
            st = dict(v["status"])
            st["privacyStatus"] = "private"
            yt.videos().update(part="status", body={"id": v["id"], "status": {
                k: st[k] for k in ("privacyStatus", "embeddable", "license", "publicStatsViewable",
                                   "selfDeclaredMadeForKids") if k in st}}).execute()
    if a.apply:
        left = [v["id"] for v in uploads(yt, ch) if v["id"] not in ours and v["status"]["privacyStatus"] != "private"]
        print("read back: not private any more:", left or "none")


def cmd_upload(a):
    yt, ch = checked()
    rec = record()
    if a.ep in rec and not a.force:
        sys.exit(f"{a.ep} already uploaded as {rec[a.ep]['video_id']}; use --force to upload again")
    desc = Path(a.desc).read_text(encoding="utf-8").strip()
    n = len(desc.encode("utf-8"))
    if n > 5000 or "<" in desc or ">" in desc:
        sys.exit(f"description is {n} UTF-8 bytes (YouTube allows 5000) or contains < >")
    body = {
        "snippet": {"title": a.title, "description": desc, "categoryId": "27",
                    "defaultLanguage": "en", "defaultAudioLanguage": "en"},
        "status": {"privacyStatus": a.privacy, "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(a.video, chunksize=8 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            print(f"  uploaded {int(status.progress() * 100)}%")
    vid = resp["id"]
    rec[a.ep] = {"video_id": vid, "title": a.title, "privacy": a.privacy, "captions": []}
    RECORD.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print("video id:", vid)
    for spec in a.srt:
        lang, path = spec.split("=", 1)
        yt.captions().insert(part="snippet", body={"snippet": {
            "videoId": vid, "language": lang, "name": CAPTION_NAMES.get(lang, lang), "isDraft": False}},
            media_body=MediaFileUpload(path, mimetype="application/octet-stream")).execute()
        rec[a.ep]["captions"].append(lang)
        RECORD.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        print("caption:", lang)
    v = yt.videos().list(part="snippet,status", id=vid).execute()["items"][0]
    caps = yt.captions().list(part="snippet", videoId=vid).execute()["items"]
    print("read back:", v["status"]["privacyStatus"], "|", v["snippet"]["title"], "| captions:",
          sorted(c["snippet"]["language"] for c in caps), "| https://youtu.be/" + vid)


def cmd_set_privacy(a):
    yt, ch = checked()
    rec = record()
    for ep in a.ep:
        vid = rec[ep]["video_id"]
        st = yt.videos().list(part="status", id=vid).execute()["items"][0]["status"]
        body = {k: st[k] for k in ("embeddable", "license", "publicStatsViewable", "selfDeclaredMadeForKids") if k in st}
        body["privacyStatus"] = a.privacy
        # videos.list can lag a few seconds behind an update, so take the update response's status
        now = yt.videos().update(part="status", body={"id": vid, "status": body}).execute()["status"]["privacyStatus"]
        rec[ep]["privacy"] = now
        RECORD.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{ep} {vid}: read back {now} | https://youtu.be/{vid}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("set-privacy")
    p.add_argument("--ep", action="append", required=True, help="episode key in published.json, e.g. s4e01")
    p.add_argument("--privacy", required=True, choices=["private", "unlisted", "public"])
    p.set_defaults(f=cmd_set_privacy)
    sub.add_parser("whoami").set_defaults(f=cmd_whoami)
    h = sub.add_parser("hide-old")
    h.add_argument("--apply", action="store_true")
    h.set_defaults(f=cmd_hide_old)
    u = sub.add_parser("upload")
    u.add_argument("--ep", required=True)
    u.add_argument("--video", required=True)
    u.add_argument("--title", required=True)
    u.add_argument("--desc", required=True)
    u.add_argument("--srt", action="append", default=[], help="lang=path, e.g. zh-Hant=ep02.zh.srt")
    u.add_argument("--privacy", default="unlisted", choices=["private", "unlisted", "public"])
    u.add_argument("--force", action="store_true")
    u.set_defaults(f=cmd_upload)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
