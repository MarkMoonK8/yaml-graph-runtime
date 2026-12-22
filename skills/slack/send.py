"""Posts a message to Slack (chat.postMessage). ``config`` comes from SKILL.md."""
import json
import urllib.request

URL = "https://slack.com/api/chat.postMessage"


def send(config: dict, text: str) -> dict:
    if config.get("dry_run"):
        return {"skipped": "dry-run", "text": text}
    token, channel = config.get("token"), config.get("channel")
    if not token or not channel:
        raise ValueError("slack: 'token' and 'channel' are required (SLACK_BOT_TOKEN, SLACK_CHANNEL)")
    req = urllib.request.Request(
        URL,
        data=json.dumps({"channel": channel, "text": text}).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        res = json.loads(r.read().decode("utf-8"))
    if not res.get("ok"):
        raise RuntimeError(f"slack error: {res.get('error', 'unknown')}")
    return {"ok": True, "channel": res.get("channel"), "ts": res.get("ts")}
