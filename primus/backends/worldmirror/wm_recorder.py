"""Per-step loss/time recorder for the Primus worldmirror backend (same format as the official run's recorder).

Enabled by sitecustomize only when WM_RECORD=1. Read-only: it does not change the model, data or optimizer.
Prints one "[wm-bench] step=..." line per step on rank 0 and writes recorder_loss.json to WM_BENCH_OUT at the end.
"""

import json
import os
import time


class Recorder:
    def __init__(self):
        from lightning.pytorch.callbacks import Callback

        outer = self

        class _CB(Callback):
            def on_train_start(self, trainer, pl_module):
                outer.t0 = time.perf_counter()
                outer.loss, outer.t = [], []
                if trainer.is_global_zero:
                    print(f"[wm-bench] recorder on_train_start max_steps={trainer.max_steps}", flush=True)

            def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
                loss = outputs["loss"] if isinstance(outputs, dict) else outputs
                v = loss.detach().float().item()  # sync so step time is real
                now = time.perf_counter()
                dt = now - (outer.t[-1] if outer.t else outer.t0)
                outer.loss.append(v)
                outer.t.append(now)
                if trainer.is_global_zero:
                    n = len(outer.t)
                    try:
                        per_gpu = int(batch["images"].shape[1])
                    except Exception:
                        per_gpu = 24
                    gpus = trainer.world_size
                    line = (
                        f"[wm-bench] step={n}/{trainer.max_steps} loss_all={v:.6f} step_time_s={dt:.3f} "
                        f"images_per_s={gpus * per_gpu / dt:.2f} images_per_s_per_gpu={per_gpu / dt:.2f} "
                        f"images_per_gpu={per_gpu}"
                    )
                    print(line, flush=True)
                    # the Primus launcher swallows plain prints from rank 0, so also use its logger and a side file
                    try:
                        from primus.core.utils.module_utils import log_rank_0

                        log_rank_0(line)
                    except Exception:
                        pass
                    if os.environ.get("WM_BENCH_OUT"):
                        os.makedirs(os.environ["WM_BENCH_OUT"], exist_ok=True)
                        with open(os.path.join(os.environ["WM_BENCH_OUT"], "steps.log"), "a") as f:
                            f.write(line + "\n")

            def on_train_end(self, trainer, pl_module):
                if trainer.is_global_zero and os.environ.get("WM_BENCH_OUT"):
                    os.makedirs(os.environ["WM_BENCH_OUT"], exist_ok=True)
                    with open(os.path.join(os.environ["WM_BENCH_OUT"], "recorder_loss.json"), "w") as f:
                        json.dump({"loss": outer.loss, "t": outer.t}, f)

        self.callback = _CB()


def install():
    import lightning.pytorch as pl

    if getattr(pl.Trainer, "_wm_recorder_installed", False):
        return
    recorder = Recorder()
    orig_init = pl.Trainer.__init__

    def _init(self, *a, **k):
        extra = [recorder.callback]
        k["callbacks"] = list(k.get("callbacks") or []) + extra
        orig_init(self, *a, **k)

    pl.Trainer.__init__ = _init
    pl.Trainer._wm_recorder_installed = True
