"""Debug S3 specifically — run 3 times and show full details."""
import requests
import json
import time

BASE = "http://localhost:8100/api/v1/cases/case0001/chat/turn"
Q = "Perform a comprehensive analysis of cyst findings across all views."

for run in range(1, 4):
    print(f"\n{'='*60}")
    print(f"  S3 RUN {run}")
    print(f"{'='*60}")
    t0 = time.time()
    r = requests.post(
        BASE,
        json={"question": Q, "history": [], "max_steps": 8, "debug": True},
        timeout=180,
    )
    elapsed = time.time() - t0
    d = r.json()
    ans = d.get("answer", "")
    imgs = d.get("images", [])
    overlay = [i for i in imgs if isinstance(i, dict) and i.get("variant") == "overlay"]
    traces = d.get("tool_traces", [])
    safety = d.get("safety_flags", []) or []

    print(f"  Time: {elapsed:.1f}s")
    print(f"  Answer: {len(ans)} chars | has_newline={chr(10) in ans}")
    print(f"  Images: {len(imgs)} ({len(overlay)} overlay)")
    print(f"  Flags: {safety}")
    print(f"  Tools:")
    for t in traces:
        a = json.dumps(t["arguments"])
        if len(a) > 60:
            a = a[:57] + "..."
        print(f"    [{t['tool_name']}] {a} ok={t['success']}")

    print(f"\n  ANSWER:")
    for line in ans.split("\n"):
        print(f"    {line}")

    ok = len(ans) > 50 and chr(10) in ans and len(overlay) >= 2
    print(f"\n  VERDICT: {'PASS' if ok else 'FAIL'}")
    time.sleep(2)
