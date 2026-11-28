"""Accuracy-based drift monitor with the brief's thresholds and an optional relative rule."""

ACTIONS = {"OK": "none", "WARNING": "prepare_retrain", "CRITICAL": "stop_and_retrain"}
SEVERITY = {"OK": 0, "WARNING": 1, "CRITICAL": 2}


def _worst(a, b):
    """Return the more severe of two statuses."""
    return a if SEVERITY[a] >= SEVERITY[b] else b


class DriftMonitor:
    """Classify each month's accuracy as OK, WARNING, or CRITICAL.

    Absolute rule (from the brief): accuracy >= warning_threshold is OK, between the
    two thresholds is WARNING, below critical_threshold is CRITICAL.

    Optional relative rule: a drop of more than relative_warning / relative_critical
    from the reference accuracy (the first month after deployment or retraining) also
    raises WARNING / CRITICAL. It catches slow drift that stays above the absolute
    thresholds. The final status is the more severe of the two rules.
    """

    def __init__(self, warning_threshold=0.9, critical_threshold=0.8,
                 relative_warning=None, relative_critical=None):
        self.warning = warning_threshold
        self.critical = critical_threshold
        self.relative_warning = relative_warning
        self.relative_critical = relative_critical
        self.reference = None
        self.history = []
        self.alerts = []

    def rebaseline(self):
        """Forget the reference accuracy; call after the model has been retrained."""
        self.reference = None

    def check(self, month, accuracy):
        """Record one month and return (status, action)."""
        if self.reference is None:
            self.reference = accuracy
        status = "OK"
        if accuracy < self.critical:
            status = "CRITICAL"
        elif accuracy < self.warning:
            status = "WARNING"

        drop = self.reference - accuracy
        if self.relative_critical is not None and drop > self.relative_critical:
            status = _worst(status, "CRITICAL")
        elif self.relative_warning is not None and drop > self.relative_warning:
            status = _worst(status, "WARNING")

        action = ACTIONS[status]
        if status != "OK":
            self.alerts.append({"month": month, "accuracy": accuracy,
                                "severity": status.lower(), "action": action})
        self.history.append({"month": month, "accuracy": accuracy, "status": status})
        return status, action

    def get_report(self):
        """Summary of the monitoring history and alerts."""
        return {
            "history": self.history,
            "alerts": self.alerts,
            "total_alerts": len(self.alerts),
            "critical_alerts": len([a for a in self.alerts if a["severity"] == "critical"]),
        }