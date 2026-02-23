"""Debug S1 — check repetition truncation works."""
import requests, json, time

BASE = "http://localhost:8100/api/v1/cases/case0001/chat/turn"
Q = "Retrieve axial slice 100 and analyze cyst findings on this slice."

for run in range(1, 3):
    print(f"\n{'='*60}")
    print(f"  S1 RUN {run}")
    print(f"{'='*60}")
    r = requests.post(BASE, json={"question": Q, "history": [], "max_steps": 6, "debug": True}, timeout=180)
    d = r.json()
    ans = d.get("answer", "")
    overlay = sum(1 for i in d.get("images", []) if isinstance(i, dict) and i.get("variant") == "overlay")
    lines = ans.split("\n")
    unique_lines = set(l.strip() for l in lines if l.strip())
    ratio = len(unique_lines) / max(len(lines), 1)
    print(f"  Answer: {len(ans)}c | lines={len(lines)} | unique={len(unique_lines)} | ratio={ratio:.2f}")
    print(f"  Overlay: {overlay}")
    has_note_repeat = ans.count("**Note:**") > 2
    print(f"  Note repeats: {ans.count('**Note:**')} | PROBLEM={has_note_repeat}")
    print(f"\n  FIRST 500 chars:")
    print(f"  {ans[:500]}")
    print(f"\n  LAST 200 chars:")
    print(f"  {ans[-200:]}")
    ok = len(ans) > 50 and overlay >= 1 and not has_note_repeat and ratio > 0.4
    print(f"\n  VERDICT: {'PASS' if ok else 'FAIL'}")
    time.sleep(2)
