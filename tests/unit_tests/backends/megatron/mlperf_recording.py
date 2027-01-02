###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A recording stand-in for ``mlperf_logging.mllog``, for tests of what the MLPerf logger emits."""

import sys
from types import SimpleNamespace

_CONSTANTS = {
    "INIT_START": "init_start",
    "INIT_STOP": "init_stop",
    "RUN_START": "run_start",
    "RUN_STOP": "run_stop",
    "SUBMISSION_BENCHMARK": "submission_benchmark",
    "SUBMISSION_ORG": "submission_org",
    "SUBMISSION_DIVISION": "submission_division",
    "SUBMISSION_PLATFORM": "submission_platform",
    "SUBMISSION_STATUS": "submission_status",
    "SEED": "seed",
    "GLOBAL_BATCH_SIZE": "global_batch_size",
    "TRAIN_SAMPLES": "train_samples",
    "EVAL_SAMPLES": "eval_samples",
    "GRADIENT_ACCUMULATION_STEPS": "gradient_accumulation_steps",
    "OPT_NAME": "opt_name",
    "OPT_BASE_LR": "opt_base_learning_rate",
    "EVAL_ACCURACY": "eval_accuracy",
    "EVAL_START": "eval_start",
    "EVAL_STOP": "eval_stop",
    "EPOCH_START": "epoch_start",
    "BLOCK_START": "block_start",
    "BLOCK_STOP": "block_stop",
}


class RecordingMllog:
    """Keeps ``(kind, key, value, metadata)`` for every record, in emission order."""

    def __init__(self):
        self.records = []
        self.config_calls = []
        self.constants = SimpleNamespace(**_CONSTANTS)
        recorder = self

        class _Logger:
            def start(self, key, value=None, metadata=None):
                recorder.records.append(("start", key, value, metadata))

            def end(self, key, value=None, metadata=None):
                recorder.records.append(("end", key, value, metadata))

            def event(self, key, value=None, metadata=None):
                recorder.records.append(("event", key, value, metadata))

        self._logger = _Logger()

    def get_mllogger(self):
        return self._logger

    def config(self, **kwargs):
        self.config_calls.append(kwargs)

    def keys(self):
        return [record[1] for record in self.records]

    def values(self, key):
        return [record[2] for record in self.records if record[1] == key]

    def metadata(self, key):
        return [record[3] for record in self.records if record[1] == key]


def install_recording_mllog(monkeypatch):
    """Make ``mlperf_logging.mllog`` the recorder for the test, on rank 0 and without a result file."""
    recorder = RecordingMllog()
    monkeypatch.setitem(sys.modules, "mlperf_logging", SimpleNamespace(mllog=recorder))
    monkeypatch.setitem(sys.modules, "mlperf_logging.mllog", recorder)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("MLLOG_OUTPUT_FILE", raising=False)
    return recorder
