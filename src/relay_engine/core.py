"""Local, single-dispatcher API. Only trusted host callbacks have side effects."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import sqlite3
import time

MODELS = ("q", "m")


@dataclass(frozen=True)
class Hardware:
    owner: str | None
    free_mib: int
    switch_s: float
    ready: tuple[str, ...] = MODELS

    def __post_init__(self):
        if (self.owner not in (*MODELS, None) or not set(self.ready) <= set(MODELS)
                or not math.isfinite(self.switch_s) or self.switch_s < 0
                or not math.isfinite(self.free_mib) or self.free_mib < 0):
            raise ValueError("Invalid hardware sample")


@dataclass(frozen=True)
class Proposal:
    solver: str
    source: str

    def __post_init__(self):
        if self.solver not in MODELS or not self.source:
            raise ValueError("Invalid proposal")


@dataclass(frozen=True)
class Outcome:
    passed: bool
    discarded: bool
    checkpoint: str | None = None

    def __post_init__(self):
        if type(self.passed) is not bool or type(self.discarded) is not bool:
            raise TypeError("Explicit verification and discard receipts required")
        if self.passed and (self.discarded or not isinstance(self.checkpoint, str)
                            or not self.checkpoint.strip()):
            raise ValueError("A pass needs a retained checkpoint")
        if not self.passed and self.checkpoint is not None:
            raise ValueError("Cannot checkpoint a rejection")


class Engine:
    """One queue per project. Keep the same router for a live conversation.

    The host owns the device lock, model clients, sandbox and artifact store.
    This journal contains only IDs, input digests and receipts. Re-submit the
    original text on dispatch. After an interruption, reconcile disk first.
    """
    def __init__(self, path, *, policy="first", router=None, classifier=None,
                 floor_mib=512, clock=time.monotonic):
        if policy not in ("first", "stage", "local"):
            raise ValueError("Unknown routing policy")
        if (policy == "first") != (router is None):
            raise ValueError("Stage and local policies need a conversation router")
        if classifier is not None:
            mode = getattr(getattr(router, "runner", None), "classifier_mode", None)
            if policy != "local" or mode or getattr(router, "has_classifier", False):
                raise ValueError("Only one classifier may select a solver")
            if not callable(classifier):
                raise TypeError("Expected a classifier callback")
        if not isinstance(floor_mib, int) or floor_mib < 0:
            raise ValueError("Invalid free memory floor")
        self.policy, self.router, self.classifier = policy, router, classifier
        self.clock, self.floor = clock, floor_mib
        self.db = sqlite3.connect(path, timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS jobs(
          pos INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, digest TEXT,
          pin TEXT, state TEXT, checkpoint TEXT);
        CREATE TABLE IF NOT EXISTS events(
          seq INTEGER PRIMARY KEY, id TEXT, kind TEXT, details TEXT);
        CREATE TABLE IF NOT EXISTS control(k INTEGER PRIMARY KEY, paused INTEGER);
        INSERT OR IGNORE INTO control VALUES(1,0);
        CREATE UNIQUE INDEX IF NOT EXISTS exclusive_owner
          ON jobs((1)) WHERE state IN ('running','unknown');
        """)

    def close(self):
        self.db.close()

    @contextmanager
    def _tx(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            yield

    def _emit(self, key, kind, **data):
        self.db.execute("INSERT INTO events(id,kind,details) VALUES(?,?,?)",
                        (key, kind, json.dumps(data, allow_nan=False)))

    def status(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM jobs ORDER BY pos")]

    def stream(self, after=0):
        for seq, key, kind, info in self.db.execute(
                "SELECT * FROM events WHERE seq>? ORDER BY seq", (after,)):
            yield {"seq": seq, "id": key, "kind": kind, **json.loads(info)}

    def explain(self, key):
        return [e for e in self.stream() if e["id"] == key]

    @property
    def paused(self):
        return bool(self.db.execute("SELECT paused FROM control").fetchone()[0])

    def pause(self):
        with self._tx():
            self.db.execute("UPDATE control SET paused=1")

    def resume(self):
        with self._tx():
            if self.db.execute("SELECT 1 FROM jobs WHERE state IN ('unknown','running')").fetchone():
                raise RuntimeError("Resolve the active attempt first")
            self.db.execute("UPDATE control SET paused=0")

    def submit(self, key, text, pin=None):
        if not key or not text.strip() or pin not in (*MODELS, None):
            raise ValueError("Expected a task ID, request and optional solver pin")
        digest = sha256(text.encode()).hexdigest()
        with self._tx():
            row = self.db.execute("SELECT digest,pin FROM jobs WHERE id=?", (key,)).fetchone()
            if row:
                if tuple(row) != (digest, pin):
                    raise ValueError("Task ID reused with different input")
                return False
            self.db.execute("INSERT INTO jobs(id,digest,pin,state) VALUES(?,?,?,'queued')",
                            (key, digest, pin))
            self._emit(key, "queued", pin=pin)
            return True

    def cancel(self, key):
        with self._tx():
            changed = self.db.execute(
                "UPDATE jobs SET state='cancelled' WHERE id=? AND state='queued'", (key,))
            if changed.rowcount:
                self._emit(key, "cancelled")
            return bool(changed.rowcount)

    def _finish(self, key, state, checkpoint=None, expected="running"):
        if not self.db.execute("UPDATE jobs SET state=?,checkpoint=? WHERE id=? AND state=?",
                               (state, checkpoint, key, expected)).rowcount:
            raise RuntimeError("Unexpected state transition")
        if state == "unknown":
            self.db.execute("UPDATE control SET paused=1")
        self._emit(key, state, checkpoint=checkpoint)

    def recover(self):
        """Call only after acquiring the host lock from a dead dispatcher."""
        with self._tx():
            for row in self.db.execute("SELECT id FROM jobs WHERE state='running'").fetchall():
                self._finish(row[0], "unknown")

    def reconcile(self, key, outcome):
        if not isinstance(outcome, Outcome) or not (outcome.passed or outcome.discarded):
            raise ValueError("Resolve the artifact before resuming")
        with self._tx():
            self._finish(key, "verified" if outcome.passed else "rejected",
                         outcome.checkpoint, "unknown")

    def _pick(self, text, pin, hw, previous, remaining):
        if pin:
            return Proposal(pin, "pin"), pin, "pin"
        if self.policy == "first":
            pick = Proposal("m" if previous else "q", "fixed")
        else:
            pick = self.router.decide(None if previous else text)
        if self.policy != "local":
            return pick, pick.solver, pick.source
        if previous:
            return pick, ("m" if previous == "q" else "q"), "verified_discard"
        proposed, reason = pick.solver, pick.source
        if reason == "fall_open" and self.classifier is not None:
            try:
                label = self.classifier(text)
            except (TimeoutError, OSError):
                label = None
            if label in MODELS:
                proposed, reason = label, "classifier"
            else:
                reason = "abstain"
        if proposed != hw.owner and hw.owner in hw.ready and (
                proposed not in hw.ready or remaining <= hw.switch_s):
            return pick, hw.owner, "avoid_unavailable_transfer"
        return pick, proposed, reason

    def run(self, key, text, *, hardware, execute, budget_s=60):
        """Dispatch at most twice. Budget limits admission, not an in-flight write.

        execute(solver, attempt_index) must return Outcome. Raise on uncertainty.
        hardware() must return a fresh Hardware sample under the device lock.
        """
        if not math.isfinite(budget_s) or budget_s <= 0:
            raise ValueError("Expected a positive admission budget")
        deadline = self.clock() + budget_s
        with self._tx():
            row = self.db.execute(
                "SELECT * FROM jobs WHERE state='queued' ORDER BY pos LIMIT 1").fetchone()
            if self.paused or not row or row["id"] != key:
                raise RuntimeError("Task is not dispatchable")
            if row["digest"] != sha256(text.encode()).hexdigest():
                raise ValueError("Request differs from the queued task")
            self.db.execute("UPDATE jobs SET state='running' WHERE id=?", (key,))
            self._emit(key, "running", policy=self.policy)
        previous = None
        try:
            for index in range(2):
                hw = hardware()
                start = self.clock()
                raw, solver, reason = self._pick(text, row["pin"], hw, previous, deadline-start)
                route_s = self.clock() - start
                hw = hardware()
                cost = hw.switch_s if solver != hw.owner else 0
                with self._tx():
                    allowed = (not self.paused and hw.free_mib >= self.floor
                               and solver in hw.ready and self.clock()+cost < deadline)
                    self._emit(key, "decision", attempt=index, proposed=raw.solver,
                               source=raw.source, reason=reason, selected=solver,
                               admitted=solver if allowed else None, owner=hw.owner,
                               free_mib=hw.free_mib, switch_s=cost, route_s=route_s)
                    if not allowed:
                        self._finish(key, "rejected" if previous else "queued")
                        return None
                out = execute(solver, index)
                if not isinstance(out, Outcome):
                    raise TypeError("Missing outcome")
                with self._tx():
                    self._emit(key, "receipt", solver=solver, attempt=index,
                               passed=out.passed, discarded=out.discarded,
                               checkpoint=out.checkpoint)
                    terminal = (out.passed or not out.discarded or index or row["pin"]
                                or self.paused or self.clock() >= deadline)
                    if terminal:
                        self._finish(key, "verified" if out.passed else
                                     "rejected" if out.discarded else "unknown", out.checkpoint)
                if self.router:
                    self.router.observe("write", True)
                    self.router.observe("run_tests", out.passed)
                if terminal:
                    return out
                previous = solver
        except BaseException:
            with self._tx():
                state = self.db.execute("SELECT state FROM jobs WHERE id=?", (key,)).fetchone()[0]
                if state == "running":
                    self._finish(key, "unknown")
            raise
