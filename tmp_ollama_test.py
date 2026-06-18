from __future__ import annotations
import json
import urllib.request

req = urllib.request.Request(
    "http://localhost:11434/api/chat",
    data=json.dumps({
        "model": "gemma2:2b",
        "stream": False,
        "messages": [{"role": "user", "content": "Say hi"}],
    }).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=20) as resp:
    body = json.loads(resp.read().decode("utf-8"))
print(body.get("message", {}).get("content", ""))
