###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""What the Megatron publisher is allowed to send.

``get_env_variables`` is not an allow-list: it returns the WHOLE environment
minus what the screen drops, and ``global_vars.py`` logs the result to MLflow
as ``env__*``. So the screen is the only thing between a credential in the
environment and a tracking server, and it is worth pinning directly.

Every credential below is obviously fake.
"""

import pytest

from primus.core.utils.git_metadata import get_env_variables

# Assembled rather than written out, so no line here reads as a key next to a
# value for a secret scanner.
DAPI = "dapi" + "0123456789abcdef" + "0123456789abcdef"


class TestTheEnvironmentScreenIsTheSharedOne:
    """It used to be a local names-only pattern: (TOKEN|SECRET|KEY).

    Two consequences, both live. It did not know PASSWORD, PASSWD, CREDENTIAL
    or AUTH, so those published under their own names. And it never looked at a
    VALUE, so a tracking URI with a PAT embedded in it published verbatim under
    any innocuous name. The same values were dropped on the AutoModel path, so
    one environment got two answers depending on which backend was running.
    """

    @pytest.mark.parametrize(
        "name,value",
        [
            ("MLFLOW_TRACKING_PASSWORD", "hunter2"),  # PASSWORD: unknown to the old pattern
            ("PRIMUS_PASSWD", "hunter2"),
            ("PRIMUS_AUTH", "x"),  # AUTH: unknown to the old pattern
            ("PRIMUS_CREDENTIAL", "x"),
            ("DATABRICKS_HOST", "https://user:" + DAPI + "@host"),  # value side
            ("PRIMUS_HARMLESS_LOOKING", DAPI),  # value side, innocuous name
        ],
    )
    def test_a_credential_does_not_reach_the_publisher(self, name, value, monkeypatch):
        monkeypatch.setenv(name, value)
        assert name not in get_env_variables()

    @pytest.mark.parametrize(
        "name,value",
        [
            ("PRIMUS_MODEL", "flux-schnell"),
            ("PRIMUS_IMAGE_DIGEST", "a3f1c08b" + "92d47e65" + "1b0c9fa2" + "7e348d10" + "5c62be94"),
            ("PRIMUS_TOKENIZER_PATH", "/data/vocab.json"),
            ("WORLD_SIZE", "8"),
        ],
    )
    def test_ordinary_provenance_still_reaches_it(self, name, value, monkeypatch):
        """Screening harder must not start costing the record. A digest under a
        digest name, and the tokeniser false friend, both survive."""
        monkeypatch.setenv(name, value)
        assert get_env_variables().get(name) == value

    def test_it_is_not_an_allow_list_and_says_so(self, monkeypatch):
        """Pinning the shape, because it is the part that surprises: anything
        unrecognised is PUBLISHED, not withheld."""
        monkeypatch.setenv("SOME_VARIABLE_NOBODY_LISTED", "value")
        assert get_env_variables()["SOME_VARIABLE_NOBODY_LISTED"] == "value"
