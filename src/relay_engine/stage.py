"""Optional Stage runner. Create one instance per conversation."""
from importlib.metadata import version
from pathlib import Path
import tomllib
from uuid import uuid4

from .core import Proposal


class Stage:
    def __init__(self, config=None):
        from switchyard.runner import Runner
        from switchyard.translation import TranslationEngine

        if version("nemo-switchyard") != "0.5.0":
            raise RuntimeError("This adapter targets nemo-switchyard 0.5.0")
        path = Path(config) if config is not None else Path(__file__).with_name("stage.toml")
        with path.open("rb") as stream:
            routes = tomllib.load(stream)["routes"]
        self.has_classifier = any("classifier" in route for route in routes.values())
        self.runner = Runner.load(path)
        if not {"q", "m"}.issubset(self.runner.targets):
            raise ValueError("Required solver targets are missing")
        self.session = str(uuid4())
        self.codec = TranslationEngine()
        self.history = []
        self.counter = 0

    def decide(self, request):
        if request is not None:
            self.history.append({"role": "user", "content": request})
        wire = {"model": self.runner.model, "messages": self.history, "max_tokens": 8192}
        decoded = self.codec.decode_request("anthropic_messages", wire)
        if decoded["diagnostics"]:
            raise ValueError("Lossy routing history conversion")
        result = self.runner.decide(decoded["request"], headers={
            "x-switchyard-session-id": self.session,
            "x-nemo-relay-session-id": self.session,
        })
        if result.metadata.algorithm != "stage_router":
            raise RuntimeError("Unexpected policy")
        return Proposal(result.selected_model_ids[0], result.metadata.evidence["source"])

    def observe(self, name, passed):
        if name not in {"write", "run_tests", "rollback"} or type(passed) is not bool:
            raise ValueError("Expected a public operation and its boolean receipt")
        self.counter += 1
        key = str(self.counter)
        self.history.extend([
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": key, "name": name, "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": key,
                 "content": "passed" if passed else "failed", "is_error": not passed}]},
        ])
