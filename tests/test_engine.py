import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from relay_engine import Engine, Hardware, Outcome, Proposal, Stage


class Router:
    def __init__(self, source="fall_open"):
        self.source = source
        self.observed = []

    def decide(self, request):
        return Proposal("q", self.source)

    def observe(self, name, passed):
        self.observed.append((name, passed))


def ready():
    return Hardware("m", 950, 0.5)


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "queue.db"

    def engine(self, **options):
        e = Engine(self.path, **options)
        self.addCleanup(e.close)
        return e

    def test_repair(self):
        for policy, expected in [("first", "qm"), ("stage", "qq"), ("local", "qm")]:
            e = self.engine(
                policy=policy, router=None if policy == "first" else Router()
            )
            calls = []

            def execute(model, index, calls=calls):
                calls.append(model)
                return (
                    Outcome(True, False, "checkpoint")
                    if index
                    else Outcome(False, True)
                )

            e.submit(policy, "task")
            e.run(policy, "task", hardware=ready, execute=execute)
            self.assertEqual("".join(calls), expected)
            self.assertEqual(e.status()[-1]["checkpoint"], "checkpoint")
            self.assertEqual(e.explain(policy)[-1]["kind"], "verified")

    def test_unknown_is_never_replayed(self):
        q = self.engine()
        q.submit("a", "edit")
        q.submit("b", "next")
        q.run("a", "edit", hardware=ready, execute=lambda *_: Outcome(False, False))
        self.assertTrue(q.paused)
        with self.assertRaises(RuntimeError):
            q.resume()
        with self.assertRaises(ValueError):
            q.reconcile("a", Outcome(False, False))
        q.reconcile("a", Outcome(False, True))
        q.resume()
        self.assertEqual([j["state"] for j in q.status()], ["rejected", "queued"])

    def test_interrupted_dispatch(self):
        q = self.engine()
        q.submit("id", "task")

        def interrupted(*args):
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            q.run("id", "task", hardware=ready, execute=interrupted)
        resumed = self.engine()
        self.assertTrue(resumed.paused)
        self.assertFalse(resumed.submit("id", "task"))
        resumed.reconcile("id", Outcome(True, False, "digest"))
        resumed.resume()
        self.assertEqual(resumed.status()[0]["state"], "verified")

    def test_crash_after_write(self):
        # Abrupt process exit skips the exception handler and connection close.
        child = """
import os, sys
from pathlib import Path
from relay_engine import Engine, Hardware
db = Path(sys.argv[1])
e = Engine(db)
e.submit("a", "edit")
def interrupted(*args):
    db.with_suffix(".candidate").write_text("new data")
    os._exit(42)
e.run("a", "edit", hardware=lambda: Hardware("q", 900, 0), execute=interrupted)
"""
        result = subprocess.run([sys.executable, "-c", child, str(self.path)], timeout=10)
        self.assertEqual(result.returncode, 42)
        q = self.engine()
        self.assertEqual(q.status()[0]["state"], "running")
        q.recover()
        self.assertTrue(q.paused)
        self.assertEqual(q.status()[0]["state"], "unknown")
        self.assertFalse(q.submit("a", "edit"))
        self.assertEqual(self.path.with_suffix(".candidate").read_text(), "new data")
        q.reconcile("a", Outcome(True, False, "recovered-checkpoint"))
        q.resume()
        self.assertEqual(q.status()[0]["state"], "verified")

    def test_block_second_owner(self):
        q = self.engine()
        q.submit("a", "1")
        q.submit("b", "2")
        other = self.engine()

        def busy(*args):
            with self.assertRaises(
                (RuntimeError, __import__("sqlite3").IntegrityError)
            ):
                other.run("b", "2", hardware=ready, execute=lambda *_: self.fail())
            return Outcome(True, False, "pass")

        q.run("a", "1", hardware=ready, execute=busy)
        self.assertEqual(other.status()[1]["state"], "queued")

    def test_memory_and_busy(self):
        q = self.engine()
        q.submit("a", "1")
        for hw in [Hardware("q", 511, 0), Hardware("m", 800, 0, ("m",))]:
            self.assertIsNone(
                q.run("a", "1", hardware=lambda hw=hw: hw, execute=lambda *_: self.fail())
            )
            self.assertIsNone(q.explain("a")[-2]["admitted"])
        self.assertEqual(q.status()[0]["state"], "queued")

    def test_avoid_handoff(self):
        q = self.engine(policy="local", router=Router())
        q.submit("a", "1")
        seen = []
        q.run(
            "a",
            "1",
            hardware=ready,
            budget_s=0.25,
            execute=lambda m, k: seen.append(m) or Outcome(True, False, "pass"),
        )
        self.assertEqual(seen, ["m"])
        self.assertEqual(q.explain("a")[2]["reason"], "avoid_unavailable_transfer")

    def test_callback_only_on_ambiguity(self):
        with self.assertRaises(TypeError):
            self.engine(policy="local", router=Router(), classifier="m")
        q = self.engine(
            policy="local",
            router=Router("dimensions"),
            classifier=lambda _: self.fail(),
        )
        q.submit("a", "question")
        q.run(
            "a",
            "question",
            hardware=ready,
            execute=lambda *_: Outcome(True, False, "a"),
        )
        for index, decision in enumerate(("m", None, "invalid")):
            e = self.engine(
                policy="local", router=Router(), classifier=lambda _, d=decision: d
            )
            key = str(index)
            e.submit(key, "test")
            e.run(
                key,
                "test",
                hardware=ready,
                execute=lambda *_: Outcome(True, False, "b"),
            )
            self.assertEqual(
                e.explain(key)[2]["admitted"], "m" if decision == "m" else "q"
            )

    def test_pin_cancel_order(self):
        q = self.engine(
            policy="local", router=Router(), classifier=lambda _: self.fail()
        )
        q.submit("a", "task", "m")
        self.assertFalse(q.submit("a", "task", "m"))
        with self.assertRaises(ValueError):
            q.submit("a", "changed", "m")
        q.submit("b", "next")
        self.assertTrue(q.cancel("b"))
        q.pause()
        with self.assertRaises(RuntimeError):
            q.run("a", "task", hardware=ready, execute=None)
        q.resume()
        q.run("a", "task", hardware=ready, execute=lambda *_: Outcome(False, True))
        self.assertEqual([j["state"] for j in q.status()], ["rejected", "cancelled"])
        self.assertEqual(
            [x["solver"] for x in q.stream() if x["kind"] == "receipt"], ["m"]
        )

    def test_deadline_is_not_reset(self):
        now = [0]
        q = self.engine(clock=lambda: now[0])
        q.submit("a", "work")

        def take_time(*args):
            now[0] += 2
            return Outcome(False, True)

        q.run("a", "work", hardware=ready, execute=take_time, budget_s=1)
        self.assertEqual(now, [2])
        self.assertEqual(q.status()[0]["state"], "rejected")

    def test_corrupt_receipts(self):
        for args in [
            (True, True, "x"),
            (False, True, "x"),
            (True, False, None),
            (True, False, " "),
            (True, False, 1),
            (1, False, "x"),
        ]:
            with self.assertRaises((ValueError, TypeError)):
                Outcome(*args)
        with self.assertRaises(ValueError):
            Hardware("bad", 1000, 0)
        with self.assertRaises(ValueError):
            Proposal("unknown", "untrusted")


@unittest.skipUnless(importlib.util.find_spec("switchyard"), "optional Stage extra")
class NativeTests(unittest.TestCase):
    def test_isolation(self):
        a, b = Stage(), Stage()
        self.assertNotEqual(a.session, b.session)
        self.assertEqual(a.decide("fix").solver, "q")
        for _ in range(2):
            a.observe("run_tests", False)
            result = a.decide(None)
        self.assertEqual(result.solver, "m")
        self.assertEqual(b.decide("unrelated").solver, "q")

    def test_real_stage_cutoff_and_bypass(self):
        from relay_engine.decisions import decision_stage

        for p, model in [(0.6, "q"), (0.8, "m"), (0.2, "q")]:
            calls = []

            def score(x, q, options, calls=calls, p=p):
                calls.append(x)
                return {"probs": [p, 1 - p], "tokens": 10}

            with decision_stage(score, fail_open=False) as stage:
                self.assertEqual(stage.decide("one").solver, model)
                stage.observe("write", True)
                stage.observe("run_tests", True)
                self.assertEqual(stage.decide("two").source, "dimensions")
                self.assertEqual(len(calls), 1)

    def test_only_one_classifier(self):
        from relay_engine.decisions import decision_stage

        with decision_stage(lambda *_: self.fail()) as stage:
            with self.assertRaisesRegex(ValueError, "Only one classifier"):
                Engine(":memory:", policy="local", router=stage, classifier=lambda _: "q")
        e = Engine(":memory:", policy="local", router=Stage(), classifier=lambda _: "q")
        e.close()

    def test_invalid_classifier_fails_open(self):
        from relay_engine.decisions import decision_stage

        with decision_stage(lambda *_: {"probs": [2, 3], "tokens": 0}) as stage:
            self.assertEqual(stage.decide("test").solver, "q")
