from __future__ import annotations

import builtins
import importlib


def test_control_and_evaluation_modules_do_not_import_cv2_at_runtime(monkeypatch) -> None:
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "cv2":
            raise AssertionError("control/evaluation import should not require cv2")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    importlib.reload(importlib.import_module("ldw_modern.control_state"))
    importlib.reload(importlib.import_module("ldw_modern.evaluation_metrics"))
