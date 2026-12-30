###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark vision record patch: which record is read, and who writes it into save."""

from types import SimpleNamespace

import pytest

from primus.backends.megatron.checkpoint.native_convert_common import TRACKER_FILENAME
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    RELEASED_VISION,
    VISION_RECORD,
    check_vision_fields,
    cut_vision_fields,
    default_vision_layer_types,
    read_vision_record,
    vision_fields_from_hf,
    write_vision_record,
)
from primus.backends.megatron.patches.args import (
    muse_spark_vision_record_patches as rec,
)
from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_vision import (
    RELEASED,
)

SMALL = check_vision_fields(
    dict(
        RELEASED_VISION,
        num_layers=6,
        hidden_size=768,
        out_hidden_size=3072,
        vision_layer_types=default_vision_layer_types(6),
    )
)


@pytest.fixture
def warned(monkeypatch):
    seen = []
    monkeypatch.setattr(rec, "warning_rank_0", lambda m, *a, **k: seen.append(m))
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    return seen


def ckpt_dir(path, record=None, tracker=True):
    path.mkdir()
    if tracker:
        (path / TRACKER_FILENAME).write_text("release")
    if record is not None:
        write_vision_record(path, record)
    return path


def run_patch(**kw):
    base = dict(
        muse_spark_vision=True,
        muse_spark_vision_fields=None,
        muse_spark_vision_num_layers=None,
        pretrained_checkpoint=None,
        load=None,
        save=None,
    )
    a = SimpleNamespace(**dict(base, **kw))
    rec.patch_muse_spark_vision_record(SimpleNamespace(extra={"backend_args": a}))
    return a


def test_only_local_rank_0_writes_the_record(tmp_path, warned, monkeypatch):
    converted = ckpt_dir(tmp_path / "converted", SMALL)
    save = tmp_path / "save"
    monkeypatch.setenv("LOCAL_RANK", "3")
    a = run_patch(pretrained_checkpoint=str(converted), save=str(save))
    assert a.muse_spark_vision_fields == SMALL and read_vision_record(save) is None
    monkeypatch.setenv("LOCAL_RANK", "0")
    run_patch(pretrained_checkpoint=str(converted), save=str(save))
    assert read_vision_record(save) == SMALL
    # unset LOCAL_RANK: rank 0 of its node
    save2 = tmp_path / "save2"
    monkeypatch.delenv("LOCAL_RANK")
    run_patch(pretrained_checkpoint=str(converted), save=str(save2))
    assert read_vision_record(save2) == SMALL
    # a non-zero local rank still checks the record already in a save that holds checkpoints
    write_vision_record(save, RELEASED_VISION)
    (save / TRACKER_FILENAME).write_text("1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    with pytest.raises(SystemExit, match="another vision tower"):
        run_patch(pretrained_checkpoint=str(converted), save=str(save))


def test_a_save_with_checkpoints_but_no_record_is_not_relabelled(tmp_path, warned):
    converted = ckpt_dir(tmp_path / "converted", SMALL)
    old = ckpt_dir(tmp_path / "old_save")  # Megatron checkpoints, no record
    # refused up front (review of #1659): recording the tower would relabel those checkpoints,
    # and without it a resume from them would not know the tower's sizes
    with pytest.raises(SystemExit, match="already holds checkpoints without"):
        run_patch(pretrained_checkpoint=str(converted), save=str(old))
    assert read_vision_record(old) is None


def test_the_mismatch_names_the_keys_that_differ(tmp_path, warned):
    converted = ckpt_dir(tmp_path / "converted", SMALL)
    save = ckpt_dir(tmp_path / "save", dict(SMALL, ffn_hidden_size=SMALL["ffn_hidden_size"] + 8))
    with pytest.raises(SystemExit) as e:
        run_patch(pretrained_checkpoint=str(converted), save=str(save))
    msg = str(e.value)
    assert "ffn_hidden_size" in msg and str(converted) in msg and "num_layers" not in msg
    other = dict(SMALL, ffn_hidden_size=SMALL["ffn_hidden_size"] + 8)
    with pytest.raises(SystemExit) as e:
        run_patch(pretrained_checkpoint=str(converted), muse_spark_vision_fields=other)
    msg = str(e.value)
    assert "differ from" in msg and "ffn_hidden_size" in msg and str(converted) in msg
    assert f"{SMALL['ffn_hidden_size'] + 8!r} vs {SMALL['ffn_hidden_size']!r}" in msg


def test_a_matching_override_stores_the_checked_record(tmp_path, warned):
    converted = ckpt_dir(tmp_path / "converted", SMALL)
    # the same sizes as JSON text: the record (a checked dict) is stored, not the text
    import json

    a = run_patch(pretrained_checkpoint=str(converted), muse_spark_vision_fields=json.dumps(SMALL))
    assert a.muse_spark_vision_fields == read_vision_record(converted)
    assert isinstance(a.muse_spark_vision_fields, dict)


def test_a_resume_reads_only_the_loaded_checkpoint(tmp_path, warned):
    converted = ckpt_dir(tmp_path / "converted", SMALL)
    run = ckpt_dir(tmp_path / "run")  # the run's own checkpoint, no record
    # Megatron loads `run`: pretrained_checkpoint's record is not read; without a record of its
    # own the sizes are not known, so the run is refused up front (review of #1659)
    with pytest.raises(SystemExit, match="has no muse_spark_vision.json"):
        run_patch(pretrained_checkpoint=str(converted), load=str(run), save=str(run))
    assert read_vision_record(run) is None  # nothing written into save
    # an override that describes `run` is kept (not checked against converted's record)
    warned.clear()
    b = run_patch(
        pretrained_checkpoint=str(converted),
        load=str(run),
        save=str(run),
        muse_spark_vision_fields=dict(RELEASED_VISION),
    )
    assert b.muse_spark_vision_fields["num_layers"] == RELEASED_VISION["num_layers"]
    assert str(run) in warned[0] and "cannot be checked" in warned[0]
    assert read_vision_record(run) is None
    # `run` with its record: used, and pretrained_checkpoint is ignored
    write_vision_record(run, SMALL)
    c = run_patch(pretrained_checkpoint=str(tmp_path / "missing"), load=str(run), save=str(run))
    assert c.muse_spark_vision_fields == SMALL
    # `load` without a checkpoint: pretrained_checkpoint is loaded, its record used
    empty = ckpt_dir(tmp_path / "empty", tracker=False)
    d = run_patch(pretrained_checkpoint=str(converted), load=str(empty), save=str(empty))
    assert d.muse_spark_vision_fields == SMALL and read_vision_record(empty) == SMALL


def test_the_record_comes_from_a_checkpoint_megatron_loads(tmp_path, warned):
    # what test_a_resume_reads_only_the_loaded_checkpoint does not cover: a stray record in a
    # `load` without a checkpoint, a run that loads nothing, a pretrained_checkpoint that holds
    # no checkpoint, the explicit-field checks, and a resume whose run and pretrained both lack
    # a record (warned anew, naming the loaded `run`)
    small = SMALL

    def at(name, record=None, tracker=True):
        return ckpt_dir(tmp_path / name, record, tracker)

    def fields_of(a):
        f = a.muse_spark_vision_fields
        return None if f is None else (f["num_layers"], f["hidden_size"])

    converted, run, bare = at("converted", small), at("run"), at("bare")
    warned.clear()
    with pytest.raises(SystemExit, match="has no muse_spark_vision.json"):
        run_patch(pretrained_checkpoint=str(bare), load=str(run))
    # a stray record in a `load` without a checkpoint does not decide the sizes
    stray = at("stray", dict(RELEASED_VISION), tracker=False)
    assert fields_of(run_patch(pretrained_checkpoint=str(converted), load=str(stray))) == (6, 768)
    # nothing loaded (from scratch): refused, the tower would keep random weights
    with pytest.raises(SystemExit, match="loads no checkpoint"):
        run_patch(load=str(stray))
    with pytest.raises(SystemExit, match="loads no checkpoint"):
        run_patch()
    # a pretrained_checkpoint that holds no checkpoint (missing or empty): refused, naming it
    for missing in (tmp_path / "nowhere", at("empty", tracker=False)):
        with pytest.raises(SystemExit, match="holds no Megatron checkpoint"):
            run_patch(pretrained_checkpoint=str(missing), load=str(stray))
    # without the tower nothing is checked
    assert run_patch(muse_spark_vision=False).muse_spark_vision_fields is None

    # explicit fields: checked (a ValueError naming the problem), any set value included
    for bad, match in (
        ("not json", "not a JSON object"),
        ([1, 2], "expected a dict"),
        ({}, "missing keys"),
        (dict(small, num_layers=6.5), "num_layers"),
        (dict(small, num_attention_heads=7), "divisible"),
        (dict(small, out_hidden_size=6144), "pixel shuffle"),
        (dict(small, bogus=1), "unknown keys"),
    ):
        with pytest.raises(SystemExit, match=match):  # fail_fast: the ValueError stops the run
            run_patch(pretrained_checkpoint=str(converted), muse_spark_vision_fields=bad)
    blank = run_patch(pretrained_checkpoint=str(converted), muse_spark_vision_fields="  ")
    assert fields_of(blank) == (6, 768)  # blank: unset, the record decides
    # against the loaded record, compared as built (both cut)
    with pytest.raises(SystemExit, match="differ from"):
        run_patch(pretrained_checkpoint=str(converted), muse_spark_vision_fields=dict(RELEASED_VISION))
    ckpt = at("ckpt", cut_vision_fields(check_vision_fields(RELEASED_VISION), 6))
    a = run_patch(
        pretrained_checkpoint=str(ckpt),
        muse_spark_vision_fields=dict(RELEASED_VISION),
        muse_spark_vision_num_layers=6,
    )
    assert a.muse_spark_vision_fields == read_vision_record(ckpt)  # checked: the record is used
    # the HF config is checked the same way: a fractional depth is refused, not truncated
    cfg = dict(RELEASED, vision_config=dict(RELEASED["vision_config"], num_hidden_layers=50.5))
    with pytest.raises(ValueError, match="num_layers"):
        vision_fields_from_hf(cfg)


def test_mock_data_runs_the_tower_without_a_checkpoint(tmp_path, warned):
    # a benchmark on synthetic data loads nothing: said once, the fields left to the config
    for flag in (True, "true"):
        warned.clear()
        a = run_patch(mock_data=flag, muse_spark_vision_fields=dict(SMALL))
        assert a.muse_spark_vision_fields == SMALL
        assert len(warned) == 1 and "RANDOM weights" in warned[0]
    assert run_patch(mock_data=True).muse_spark_vision_fields is None  # the released sizes
    # every other run that loads nothing is still refused
    for flag in (False, "false", None):
        with pytest.raises(SystemExit, match="loads no checkpoint"):
            run_patch(mock_data=flag)
    # a mock run that loads a checkpoint is checked as any other
    converted = ckpt_dir(tmp_path / "converted", SMALL)
    warned.clear()
    a = run_patch(mock_data=True, pretrained_checkpoint=str(converted))
    assert a.muse_spark_vision_fields == SMALL and not any("RANDOM" in w for w in warned)


def test_the_log_names_the_cut_depth(tmp_path, warned, monkeypatch):
    logged = []
    monkeypatch.setattr(rec, "log_rank_0", lambda m, *a, **k: logged.append(m))
    converted = ckpt_dir(tmp_path / "converted", check_vision_fields(RELEASED_VISION))
    run_patch(pretrained_checkpoint=str(converted), muse_spark_vision_num_layers=4)
    assert "50 layers (built: the first 4" in logged[-1]


def test_explicit_fields_of_a_checkpoint_without_a_record_are_recorded_in_save(tmp_path, warned):
    # review of #1659: a later resume from save (load = save) then builds the same tower
    bare = ckpt_dir(tmp_path / "bare")
    save = tmp_path / "save"
    a = run_patch(pretrained_checkpoint=str(bare), save=str(save), muse_spark_vision_fields=dict(SMALL))
    assert a.muse_spark_vision_fields == SMALL and read_vision_record(save) == SMALL


def test_a_stale_record_without_checkpoints_is_rewritten(tmp_path, warned):
    # review of #1659: a run that stopped before its first save left only a record
    converted = ckpt_dir(tmp_path / "converted", SMALL)
    save = tmp_path / "save"
    save.mkdir()
    write_vision_record(save, RELEASED_VISION)
    run_patch(pretrained_checkpoint=str(converted), save=str(save))
    assert read_vision_record(save) == SMALL


def test_the_recorded_placeholder_ids_reach_the_run_and_its_saves(tmp_path, warned):
    # review of #1659: the converter's ids (from the HF config) are recorded and used
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        read_record_placeholder_ids,
    )

    converted = ckpt_dir(tmp_path / "converted")
    ids = {"muse_spark_image_token_id": 7, "muse_spark_video_token_id": 8, "muse_spark_audio_token_id": 9}
    write_vision_record(converted, SMALL, ids)
    save = tmp_path / "save"
    a = run_patch(pretrained_checkpoint=str(converted), save=str(save))
    assert {k: getattr(a, k) for k in ids} == ids
    assert read_record_placeholder_ids(save) == ids and read_vision_record(save) == SMALL
    # a record without ids (an older conversion) leaves the run's ids as they are
    assert read_record_placeholder_ids(ckpt_dir(tmp_path / "old", SMALL)) is None


def test_the_placeholder_ids_in_save_must_match_too(tmp_path, warned):
    # third review of #1659: the same tower with other placeholder ids is not "the same record"
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        read_record_placeholder_ids,
    )

    ids = {"muse_spark_image_token_id": 7, "muse_spark_video_token_id": 8, "muse_spark_audio_token_id": 9}
    other = dict(ids, muse_spark_image_token_id=99)
    converted = ckpt_dir(tmp_path / "converted")
    write_vision_record(converted, SMALL, ids)
    # a save with checkpoints and other ids: refused
    held = ckpt_dir(tmp_path / "held")
    write_vision_record(held, SMALL, other)
    with pytest.raises(SystemExit, match="other placeholder ids"):
        run_patch(pretrained_checkpoint=str(converted), save=str(held))
    # a save without checkpoints, or a record without ids: this run's ids are written
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    write_vision_record(fresh, SMALL, other)
    run_patch(pretrained_checkpoint=str(converted), save=str(fresh))
    assert read_record_placeholder_ids(fresh) == ids
    # a record without ids over existing checkpoints is never rewritten (they were saved under it)
    old = ckpt_dir(tmp_path / "old", SMALL)
    run_patch(pretrained_checkpoint=str(converted), save=str(old))
    assert read_record_placeholder_ids(old) is None and read_vision_record(old) == SMALL
    assert "left as it is" in warned[-1]


def test_a_save_that_is_the_loaded_directory_by_another_path_is_left_alone(tmp_path, warned):
    # third review of #1659: a symlink to the loaded directory is the loaded directory
    run = ckpt_dir(tmp_path / "run")
    link = tmp_path / "link"
    link.symlink_to(run)
    a = run_patch(load=str(run), save=str(link), muse_spark_vision_fields=dict(SMALL))
    assert a.muse_spark_vision_fields == SMALL and read_vision_record(run) is None


def test_the_recorded_ids_are_read_strictly(tmp_path):
    # review of #1659: a record that is not an object, and unknown id names, are refused
    import json

    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        read_record_placeholder_ids,
    )

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / VISION_RECORD).write_text("[1, 2]")
    with pytest.raises(ValueError, match="not a Muse Spark vision record"):
        read_record_placeholder_ids(bad)
    odd = tmp_path / "odd"
    odd.mkdir()
    (odd / VISION_RECORD).write_text(
        json.dumps({"muse_spark_vision_fields": SMALL, "placeholder_ids": {"foo": 1}})
    )
    with pytest.raises(ValueError, match="unknown placeholder id fields"):
        read_record_placeholder_ids(odd)


def test_save_records_the_depth_the_run_builds(tmp_path, warned):
    # fifth review of #1659: with muse_spark_vision_num_layers the save's record holds the cut
    # tower, so a resume from save builds the same depth
    converted = ckpt_dir(tmp_path / "converted", dict(RELEASED_VISION))
    save = tmp_path / "save"
    run_patch(pretrained_checkpoint=str(converted), save=str(save), muse_spark_vision_num_layers=4)
    assert read_vision_record(save)["num_layers"] == 4


def test_a_recorded_id_that_replaces_the_runs_is_warned(tmp_path, warned):
    # fifth review of #1659: the checkpoint's ids win, said as a warning
    converted = ckpt_dir(tmp_path / "converted")
    write_vision_record(
        converted,
        SMALL,
        {"muse_spark_image_token_id": 7, "muse_spark_video_token_id": 8, "muse_spark_audio_token_id": 9},
    )
    a = run_patch(pretrained_checkpoint=str(converted), muse_spark_image_token_id=200092)
    assert a.muse_spark_image_token_id == 7
    assert any("muse_spark_image_token_id=200092 is replaced by 7" in w for w in warned)
