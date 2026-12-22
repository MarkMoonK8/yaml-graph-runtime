"""AWS Lambda entry point: ``ygr.aws_lambda.handler``.

Events::

    {"graph": "g", "input": {...}, "thread_id": "...", "dry_run": false}   invoke (thread_id optional)
    {"graph": "g", "thread_id": "...", "resume": <value>}                  answer an interrupt / retry
    {"graph": "g", "thread_id": "...", "checkpoint_id": "..."}             replay from a checkpoint

Use an S3 or DynamoDB store as the checkpointer: the Lambda disk does not survive.
Project directory: ``event.project`` -> ``YGR_PROJECT`` -> the package root (LAMBDA_TASK_ROOT).
The loaded project and its runtime are cached across warm invocations.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from .runtime import Runtime

logging.getLogger().setLevel(logging.INFO)
_RUNTIMES: dict[str, Runtime] = {}


def _runtime(event) -> Runtime:
    root = Path(os.environ.get("LAMBDA_TASK_ROOT", "."))
    path = str((root / (event.get("project") or os.environ.get("YGR_PROJECT", "."))).resolve())
    if path not in _RUNTIMES:
        _RUNTIMES[path] = Runtime(path)
    return _RUNTIMES[path]


def handler(event, context=None):
    event = event or {}
    if "graph" not in event:
        raise ValueError("event needs 'graph'")
    rt = _runtime(event)
    graph, thread = event["graph"], event.get("thread_id")
    if "resume" in event:
        if not thread:
            raise ValueError("'resume' needs 'thread_id'")
        run = rt.resume(graph, thread, event["resume"])
    else:
        run = rt.invoke(graph, event.get("input"), thread_id=thread, checkpoint_id=event.get("checkpoint_id"),
                        dry_run=bool(event.get("dry_run")))
    rt.forget(graph, run.thread_id)
    summary = {"graph": run.graph, "thread_id": run.thread_id, "status": run.status, "checkpoint": run.checkpoint_id,
               "next": run.next, "interrupts": [i.__dict__ for i in run.interrupts], "error": run.error,
               "usage": run.usage.to_dict()}
    print(json.dumps(summary, ensure_ascii=False, default=str))
    if run.status == "failed":                       # so Lambda counts an error, and retries a scheduled run
        raise RuntimeError(run.error)
    return summary
