"""Loader for any dataset converted to the Hypersim per-frame layout."""

from primus.backends.vision.worldmirror.training.data.train.hypersim import (
    HyperSim_Multi,
)


class FrameFolder_Multi(HyperSim_Multi):
    """Same files and sampling as ``HyperSim_Multi``, with a required dataset name.

    Use it for TartanAir, TUM RGB-D and any other set written by the converters in
    ``examples/vision/data_prep``. ``dataset_name`` is the label the losses see and the stem of the
    metadata cache file. Keep ``is_metric=True`` only if the depth is in meters.
    """

    def __init__(self, *args, split, ROOT, dataset_name, is_metric=True, max_interval=4, **kwargs):
        super().__init__(
            *args,
            split=split,
            ROOT=ROOT,
            dataset_name=dataset_name,
            is_metric=is_metric,
            max_interval=max_interval,
            **kwargs,
        )
