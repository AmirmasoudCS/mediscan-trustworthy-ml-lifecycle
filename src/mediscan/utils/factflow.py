"""FactFlow: a minimal lifecycle logger that records key events as JSON."""

import json
from datetime import datetime
from pathlib import Path


class FactFlow:
    """Append-only log of important facts (biases found, versions, decisions)."""

    def __init__(self, log_path):
        self.log_path = Path(log_path)
        self.facts = []
        if self.log_path.exists():
            with open(self.log_path, encoding="utf-8") as f:
                self.facts = json.load(f)

    def log_fact(self, stage, fact_type, content):
        """Record one fact and persist the log to disk.

        Args:
            stage: Lifecycle stage, e.g. "data_understanding".
            fact_type: Kind of fact, e.g. "bias_detected".
            content: JSON-serializable dict with the details.
        """
        self.facts.append({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "stage": stage,
            "type": fact_type,
            "content": content,
        })
        self._save()

    def _save(self):
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(self.facts, f, ensure_ascii=False, indent=2)