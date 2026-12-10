"""Night Watch HTTP service: GET /health, POST /decide.

Each request is validated (400s), then placed in its night's seq order. A night is processed strictly
one event at a time, in seq order, under its own lock; separate nights never wait on each other.
"""
import asyncio
import contextlib
import json
import logging
import os
import re
import time
import urllib.request
from datetime import datetime

from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("nightwatch")

ANSWER_BUDGET = 7.5  # s; the grader gives up after 8 s and then counts the event as having no effect
SESSION_TTL = 1800  # s a night is kept after SESSION_END (late duplicates still get their stored reply)


class Bad(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.status, self.code = status, code


# ---------- validation (Problem Statement §7, §8.4) ----------
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
OPTIONAL, NULLABLE = "optional", "nullable"  # markers: may be absent/null; key required but may be null


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def s(v):
    return isinstance(v, str)


def nonneg(v):
    return is_int(v) and v >= 0


def pos(v):
    return is_int(v) and v > 0


def boolean(v):
    return isinstance(v, bool)


def obj(v):
    return isinstance(v, dict)


def ts(v):
    if not (isinstance(v, str) and TS_RE.fullmatch(v)):
        return False
    try:
        datetime.fromisoformat(v)
        return True
    except ValueError:
        return False


def day(v):
    if not (isinstance(v, str) and DATE_RE.fullmatch(v)):
        return False
    try:
        datetime.strptime(v, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def one_of(*values):
    return lambda v: isinstance(v, str) and v in values


def accounts(v):
    if not isinstance(v, list):
        return False
    for a in v:
        if not isinstance(a, dict):
            return False
        check(a, {"account_id": s, "customer_id": s, "balance": nonneg})
    return True


CUSTOMER = {
    "id": s, "segment": one_of("STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"),
    "age_band": one_of("18-25", "26-35", "36-45", "46-59", "60+"), "account_age_days": nonneg,
    "last_active_days": nonneg, "avg_monthly_out": nonneg, "home_geo": s,
}
TYPES = {
    "ANALYST_VERDICT": {"ref_seq": pos, "verdict": one_of("FRAUD", "LEGIT")},
    "BENEFICIARY_ADD": {"customer": CUSTOMER, "beneficiary": {"account_id": s, "bank": s, "name": s}},
    "BILL_PAY": {"customer": CUSTOMER, "account_id": s, "amount": pos, "biller_category": s},
    "CARD_TXN": {"customer": CUSTOMER, "account_id": s, "amount": pos, "card_id": s,
                 "merchant": {"id": s, "category": s, "country": s}, "entry_mode": one_of("ONLINE", "POS")},
    "DEVICE_CHANGE": {"customer": CUSTOMER, "old_device_id": s, "new_device_id": s},
    "LOGIN": {"customer": CUSTOMER, "device_id": s, "geo": s, "success": boolean},
    "MFS_CASHOUT": {"customer": CUSTOMER, "account_id": s, "amount": pos, "agent_id": s, "geo": s,
                    "memo": (OPTIONAL, s)},
    "PASSWORD_RESET": {"customer": CUSTOMER, "device_id": s, "method": s},
    "REMITTANCE_IN": {"customer": CUSTOMER, "account_id": s, "amount": pos, "source_country": s},
    "RULES_UPDATE": {"rules": obj},
    "SALARY_CREDIT": {"customer": CUSTOMER, "account_id": s, "amount": pos, "source": s},
    "SESSION_END": {},
    "SESSION_START": {"config": {"night_start": ts, "night_end": ts, "hold_capacity_per_hour": nonneg,
                                 "gap_timeout_ms": pos, "accounts": accounts, "rules": obj}},
    "SIM_SWAP": {"customer": CUSTOMER},
    "TRANSFER": {"customer": CUSTOMER, "account_id": s, "amount": pos,
                 "rail": one_of("NPSB", "BEFTN", "RTGS", "INTERNAL"), "device_id": s, "geo": s,
                 "counterparty": {"account_id": s, "bank": s, "name": s, "first_seen": (NULLABLE, day)},
                 "memo": (OPTIONAL, s)},
}


def check(data, spec):
    for key, rule in spec.items():
        if isinstance(rule, tuple):  # (OPTIONAL|NULLABLE, validator)
            kind, rule = rule
            if kind == NULLABLE and key not in data:
                raise Bad(400, "MISSING_FIELD")
            if data.get(key) is None:
                continue
        v = data.get(key)
        if v is None:
            raise Bad(400, "MISSING_FIELD")
        if isinstance(rule, dict):
            if not isinstance(v, dict):
                raise Bad(400, "INVALID_FIELD")
            check(v, rule)
        elif not rule(v):
            raise Bad(400, "INVALID_FIELD")


def parse(raw):
    """Return the event, or raise Bad with the single problem it has."""
    try:
        ev = json.loads(raw)
    except ValueError:
        raise Bad(400, "MALFORMED_JSON")
    if not isinstance(ev, dict):
        raise Bad(400, "MALFORMED_JSON")
    for k in ("session_id", "seq", "type", "ts", "received_at"):
        if ev.get(k) is None:
            raise Bad(400, "MISSING_FIELD")
    if not (s(ev["session_id"]) and pos(ev["seq"]) and s(ev["type"]) and ts(ev["ts"]) and ts(ev["received_at"])):
        raise Bad(400, "INVALID_FIELD")
    if ev["type"] not in TYPES:
        raise Bad(400, "UNKNOWN_TYPE")
    if engine.epoch(ev["received_at"]) < engine.epoch(ev["ts"]):
        raise Bad(400, "INVALID_FIELD")
    if ev["type"] == "SESSION_START" and ev["seq"] != 1:
        raise Bad(400, "INVALID_FIELD")
    night = NIGHTS.get(ev["session_id"])
    if night is None and ev["type"] != "SESSION_START":
        raise Bad(400, "UNKNOWN_SESSION")
    check(ev, TYPES[ev["type"]])
    if night and ev["type"] in engine.MONEY_IN | engine.MONEY_OUT:
        known = night.bank.avail
        if ev["account_id"] not in known:
            raise Bad(400, "UNKNOWN_ACCOUNT")
        if ev["type"] == "TRANSFER" and ev["rail"] == "INTERNAL" and ev["counterparty"]["account_id"] not in known:
            raise Bad(400, "UNKNOWN_ACCOUNT")
    return ev


# ---------- rules: compiled in the background, ACK right away ----------
async def compile_texts(texts):  # tests replace this
    from .compiler import compile_rules
    return await compile_rules(texts)


def start_compile(spec):
    async def run():
        texts = [r["text"] for r in spec.get("rules") or [] if r.get("enabled") is True]
        t0 = time.monotonic()
        try:
            compiled = await compile_texts(texts) if texts else {}
        except Exception:  # a ruleset we cannot compile still gets its ACK; its rules never match
            log.exception("compile failed")
            compiled = {}
        failed = sum(1 for x in texts if not compiled.get(x))
        log.info("compiled %s: %d rules, %d failed, %.2fs", spec.get("version"), len(texts), failed,
                 time.monotonic() - t0)
        try:
            return engine.make_ruleset(spec, compiled)
        except Exception:
            log.exception("bad ruleset")
            return engine.EMPTY_RULESET

    return asyncio.ensure_future(run())


# ---------- per-night sequencing ----------
class Pending:
    def __init__(self, fp, ev):
        self.fp, self.ev, self.arrived = fp, ev, time.monotonic()
        self.fut = asyncio.get_running_loop().create_future()
        self.rules = start_compile(ev["rules"]) if ev["type"] == "RULES_UPDATE" else None


class NightSession:
    def __init__(self, ev, fp):
        cfg = ev["config"]
        self.bank = engine.Night(cfg)
        self.gap = cfg["gap_timeout_ms"] / 1000
        self.rules = start_compile(cfg["rules"])
        self.next = 2
        self.pending = {}
        self.done = {1: (fp, 200, engine.ACK)}  # seq -> (fingerprint, status, body)
        self.lock = asyncio.Lock()

    async def submit(self, ev, fp):
        seq = ev["seq"]
        if seq in self.done:
            f, status, body = self.done[seq]
            return (status, body) if f == fp else (409, {"error": "PAYLOAD_MISMATCH"})
        p = self.pending.get(seq)
        if p is not None:
            if p.fp != fp:
                return 409, {"error": "PAYLOAD_MISMATCH"}
        elif seq < self.next:
            return 409, {"error": "STALE_SEQ"}
        else:
            p = self.pending[seq] = Pending(fp, ev)
            await self.drain()
        try:
            return await asyncio.wait_for(asyncio.shield(p.fut), self.gap)
        except asyncio.TimeoutError:  # waited gap_timeout_ms: give up every missing seq below this one
            await self.drain(give_up_below=seq)
            return await p.fut

    async def drain(self, give_up_below=0):
        async with self.lock:
            while True:
                p = self.pending.pop(self.next, None)
                if p is not None:
                    try:
                        await self.process(p)
                    except Exception:  # never let one bad event stall the whole night
                        log.exception("seq %d failed", self.next)
                        if not p.fut.done():
                            self.done[self.next] = (p.fp, 500, {"error": "INTERNAL"})
                            p.fut.set_result((500, {"error": "INTERNAL"}))
                elif self.next < give_up_below:
                    log.info("gave up seq %d", self.next)
                else:
                    break
                self.next += 1

    async def process(self, p):
        ev = p.ev
        rs = None
        if ev["type"] == "RULES_UPDATE":
            self.rules = p.rules
        elif ev["type"] in engine.MONEY_OUT and not (ev["account_id"] in self.bank.frozen
                                                     or self.bank.avail[ev["account_id"]] < ev["amount"]):
            try:  # only events that reach the rule engine (step 4) wait for the rules
                rs = await asyncio.wait_for(asyncio.shield(self.rules),
                                            max(0.01, ANSWER_BUDGET - (time.monotonic() - p.arrived)))
            except asyncio.TimeoutError:  # the grader has stopped waiting: the event is lost, no effect
                log.warning("seq %d: rules not compiled in time, dropped", ev["seq"])
                self.done[ev["seq"]] = (p.fp, 503, {"error": "TIMEOUT"})
                p.fut.set_result(self.done[ev["seq"]][1:])
                return
        body = engine.apply(self.bank, ev, rs)
        self.done[ev["seq"]] = (p.fp, 200, body)
        p.fut.set_result((200, body))
        if ev["type"] == "SESSION_END":
            asyncio.get_running_loop().call_later(SESSION_TTL, NIGHTS.pop, ev["session_id"], None)


NIGHTS = {}


def fingerprint(ev):  # a duplicate is the same event; received_at is network noise
    return json.dumps({k: v for k, v in ev.items() if k != "received_at"}, sort_keys=True, separators=(",", ":"))


async def decide_raw(raw):
    try:
        ev = parse(raw)
        fp = fingerprint(ev)
        night = NIGHTS.get(ev["session_id"])
        if night is None:  # parse() guarantees this is a SESSION_START with seq 1
            NIGHTS[ev["session_id"]] = NightSession(ev, fp)
            status, body = 200, engine.ACK
        else:
            status, body = await night.submit(ev, fp)
        log.info("%s #%s %s -> %s %s", ev["session_id"], ev["seq"], ev["type"], status,
                 body.get("decision") or body.get("error"))
    except Bad as e:
        status, body = e.status, {"error": e.code}
        log.info("rejected %s %s", status, e.code)
    return status, body


async def health(request):
    return JSONResponse({"status": "ok"})


async def decide(request):
    status, body = await decide_raw(await request.body())
    return JSONResponse(body, status_code=status)


KEEP_AWAKE_EVERY = 300  # s; Render's free plan sleeps after 15 min without inbound traffic


async def keep_awake():
    """Call our own public URL now and then: it comes back in through Render's edge, so it counts as
    inbound traffic and the free instance never goes to sleep. Render sets RENDER_EXTERNAL_URL."""
    url = os.environ.get("RENDER_EXTERNAL_URL")
    while url:
        await asyncio.sleep(KEEP_AWAKE_EVERY)
        try:
            await asyncio.to_thread(lambda: urllib.request.urlopen(url.rstrip("/") + "/health", timeout=30).close())
        except Exception as e:
            log.warning("keep-awake ping failed: %s", e)


@contextlib.asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(keep_awake())
    yield
    task.cancel()


app = Starlette(routes=[Route("/health", health), Route("/decide", decide, methods=["POST"])], lifespan=lifespan)
