###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``dp_replicas`` on CPU (see ``slice_replicas_worker.py``): a real hybrid-sharded pipeline of ``pp`` x R x S gloo ranks, whose all-reduces on
the replicate group are counted, against the slice of every virtual rank at ``dp_replicas: R`` on S ranks: the slice's end-of-step
all-reduces equal the real rank's replicate all-reduces (calls, sizes, bytes), the real all-reduces work in place on the storage of the
sharded gradients (so the slice holds nothing resident: its live tensor bytes after a step equal those of ``dp_replicas: 1``), the gradients
and losses are bitwise those of ``dp_replicas: 1``, and (ZBV cases, which shard with ``reshard_after_forward: false``) every parameter's
gradient of the slice that replays the real rank's carry equals the real rank's, and a ZBV slice made with ``reshard_after_forward: true`` is
refused at set-up."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    slice_replicas_worker as srw,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures.torch_caps import (  # noqa: E402
    requires_torch_pipelining,
)


@pytest.fixture
def result_dir(tmp_path):
    return tmp_path


@requires_torch_pipelining
@pytest.mark.parametrize("case", sorted(srw.CASES))
def test_the_slice_all_reduces_what_hsdp_replicate_all_reduces(case, result_dir):
    srw.spawn_case(
        "real", case, str(result_dir)
    )  # first: it leaves the gradients and the recording the slice is compared with
    srw.spawn_case("slice", case, str(result_dir))
    spec = srw.CASES[case]
    real = srw.load(str(result_dir), "real")
    sliced = srw.load(str(result_dir), "slice")
    assert len(real) == srw.world_of(case, "real") and len(sliced) == spec["S"]
    for r in real:
        assert not r["problems"]
        # the real HSDP step: the gradient all-reduces are on the replicate group (and there is at least one); every other all-reduce
        # is torch's one-element int32 flag over the pipeline group (the ranks of the other stages), not data-parallel traffic
        assert all(
            n == 1 and d == "torch.int32" and len(ranks) == spec["pp"] for ranks, n, d in r["others"]
        ), r
        assert r["ops"] > 0 and set(r["dtypes"]) == {"torch.float32"}, r
        assert len(r["replicate_ranks"]) == spec["R"], r
        # the premise of "no resident buffer": every replicate all-reduce works on the storage that backs a sharded gradient
        assert r["unshared"] == 0 and r["grad_storages"] > 0, r
    for s in sliced:
        assert not s["problems"]
        for entry in s["per_k"]:
            k = entry["k"]
            # the ZBV slice made with reshard_after_forward: true was refused at set-up (None: not a ZBV case)
            assert entry["resharding_refused"] is (True if spec["schedule"] == "zbv" else None), entry
            if spec.get("vs_real"):
                # all of the gradients the real rank has were compared, and the only trainable parameters without one (in the real rank
                # too: the name sets are equal) are the ones the model declares without a gradient: no stage lost its gradients
                assert entry["compared_with_real"] == entry["with_grad"] > 0, entry
                declared = srw.sfw._declared_grad_free(srw.sfw._spec(spec))
                assert all(n.startswith(declared) for n in entry["without_grad"]), entry
            else:
                assert entry["compared_with_real"] is None
            for r in (r for r in real if r["k"] == k):
                sizes = sorted(tuple(x) for x in r["sizes"])
                assert sizes == sorted(tuple(x) for x in entry["counted_sizes"]), (
                    k,
                    sizes,
                    entry["counted_sizes"],
                )
                assert r["ops"] == entry["counted_ops"][0] == entry["counted_ops"][1] == entry["arith_ops"]
                assert (
                    r["bytes"]
                    == entry["counted_bytes"][0]
                    == entry["counted_bytes"][1]
                    == entry["arith_bytes"]
                )
                assert entry["arith_bytes"] > 0
                # nothing resident: the scratch is the largest buffer and is freed, and the live tensor bytes equal those at R = 1
                assert entry["resident_bytes"] == [0, 0] and entry["reduce_live"] == [0, 0], entry
                assert entry["scratch_bytes"] == [max(n for n, _ in entry["arith_sizes"]) * 4] * 2, entry
                assert entry["held"][0] == entry["held"][1] > 0, entry
