"""Replay a night file (Night_Watch_Night_0.json format) against a running service and diff every graded field.

    python tests/replay.py tests/night0.json http://127.0.0.1:8000

"seq" deliveries are sent one at a time; an "ooo" block is sent concurrently in its wave's order.
The session_id gets a unique suffix so the same file can be replayed against a long-running server.
"""
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

GRADED = ("decision", "reason_codes", "matched_rules", "actions", "balance_after")


def same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def diff(exp_status, exp_body, status, body):
    """Differences between the expected and the actual answer, as the grader compares them."""
    if status != exp_status:
        return [f"status {status} (want {exp_status}) body={body}"]
    if exp_status != 200:
        return [] if body.get("error") == exp_body.get("error") else [f"error {body.get('error')} (want {exp_body.get('error')})"]
    errs = [f"{k}={json.dumps(body.get(k))} (want {json.dumps(exp_body[k])})"
            for k in GRADED if k in exp_body and not same(body.get(k), exp_body[k])]
    facts = body.get("facts") or {}
    errs += [f"facts[{k}]={json.dumps(facts.get(k, '<absent>'))} (want {json.dumps(v)})"
             for k, v in (exp_body.get("facts") or {}).items() if not same(facts.get(k, "<absent>"), v)]
    extra = set(facts) - set(exp_body.get("facts") or {})
    if extra and "facts" in exp_body:
        errs.append(f"extra facts {sorted(extra)}")
    return errs


def post(base, event):
    req = urllib.request.Request(base.rstrip("/") + "/decide", data=json.dumps(event).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            status, body = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, body = e.code, json.loads(e.read() or b"{}")
    return status, body, time.monotonic() - t0


def replay(path, base):
    night = json.load(open(path, encoding="utf-8"))
    suffix = f"-r{int(time.time() * 1000) % 10**8}"
    deliveries = night["deliveries"]
    for d in deliveries:
        d["event"]["session_id"] += suffix
    results, i = [], 0
    while i < len(deliveries):
        d = deliveries[i]
        if d["wave"] == "ooo":
            block = [x for x in deliveries[i:] if x["wave"] == "ooo" and x.get("block") == d.get("block")]
            by_seq = {x["event"]["seq"]: x for x in block}
            order = night["waves"][d["block"]]["order"]
            with ThreadPoolExecutor(len(order)) as pool:
                futs = []
                for seq in order:
                    futs.append((by_seq[seq], pool.submit(post, base, by_seq[seq]["event"])))
                    time.sleep(0.03)
                results += [(x, f.result()) for x, f in futs]
            i += len(block)
        else:
            results.append((d, post(base, d["event"])))
            i += 1
    failures = 0
    for d, (status, body, secs) in sorted(results, key=lambda r: r[0]["event"]["seq"]):
        errs = diff(d["status"], d["body"], status, body)
        failures += bool(errs)
        ev = d["event"]
        print(f"{'FAIL' if errs else 'ok  '} seq {ev['seq']:>3} {ev['type']:<15} {secs:5.2f}s", "; ".join(errs))
    print(f"{len(results) - failures}/{len(results)} deliveries match")
    return failures == 0


if __name__ == "__main__":
    sys.exit(0 if replay(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000") else 1)
