"""CleanFeed independent evaluation harness: synthetic ground truth, metrics, evaluation CLI.

This package is the judge, not the thing being judged: it must never import engine internals
beyond the public contract in ``cleanfeed.api``.
"""

__all__ = ["synth", "metrics", "evaluate"]
