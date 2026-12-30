###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the log-line redactor.

The redactor's own contract, independent of any caller. It is the one place in
the tree that REWRITES rather than drops, so what it may and may not touch is
worth pinning precisely -- see the module docstring for why that exception
exists here and nowhere on the param side.

Every credential below is obviously fake, and ASSEMBLED rather than written
out, for the reason test_secret_filter.py gives: a scanner matches on shape,
not provenance, so a literal would fail the repository's gitleaks hook.
"""

import re

import pytest

import primus.core.utils.log_redact as mlflow_redact
from primus.core.utils import secret_filter
from primus.core.utils.log_redact import REDACTED, redact_secrets

_HEX32 = "0123456789abcdef" * 2
_DATABRICKS_PAT = "dapi" + _HEX32
_GITHUB_PAT = "ghp_" + "0123456789abcdefghijklmnopqrstuvwxyz"
_HF_TOKEN = "hf_" + "abcdefghijklmnopqrstuvwxyz0123456789"
# No issuer prefix: shape cannot see these, only the assignment's name can.
_AWS_SECRET = "wJalrXUtnFEMIK" + "7MDENGbPxRfiCY" + "EXAMPLEKEY"
_CLIENT_SECRET = "dose" + "8f2b1c9a4d7e3f6b" + "5a8c2d1e4f7a9b"

STAMP = "[20261203 13:16:53][rank-0/8][INFO]     [--x.py:1] : "


class TestPersonalTokensAreRemoved:
    """The exposure this exists for.

    Org-level provenance on a shared node is unremarkable; a PERSON'S OWN token
    is not, and a shared tracking server is read by more people than the node.
    Six of KNOWN_TOKEN's seven entries name a per-user credential.
    """

    @pytest.mark.parametrize(
        "line, secret",
        [
            (f"MLFLOW_TRACKING_URI=databricks://adb-123.7#{_DATABRICKS_PAT}", _DATABRICKS_PAT),
            (f"HF_TOKEN={_HF_TOKEN}", _HF_TOKEN),
            (f"Primus Args : train pretrain --gh-token {_GITHUB_PAT}", _GITHUB_PAT),
            (f"AWS_SECRET_ACCESS_KEY={_AWS_SECRET}", _AWS_SECRET),
            ("MLFLOW_TRACKING_PASSWORD=hunter2-correct-horse", "hunter2-correct-horse"),
            (f"DATABRICKS_CLIENT_SECRET={_CLIENT_SECRET}", _CLIENT_SECRET),
            (f"  mlflow.tracking_uri : databricks://a.b#{_DATABRICKS_PAT} (str)", _DATABRICKS_PAT),
        ],
    )
    def test_the_credential_does_not_survive(self, line, secret):
        out = redact_secrets(STAMP + line)
        assert secret not in out
        assert REDACTED in out

    def test_shape_and_name_are_complementary_not_redundant(self):
        """Neither test alone is enough, which is why both run.

        Shape sees a token embedded in a URI, where there is no name to read.
        The name test sees a prefix-less credential, whose format no list
        enumerates. Dropping either one reopens a measured gap.
        """
        embedded = f"connecting to postgres://trainer:p4ssw0rdLongEnough@db:5432/x"
        prefixless = f"AWS_SECRET_ACCESS_KEY={_AWS_SECRET}"

        # Shape alone catches the first and misses the second.
        assert secret_filter.KNOWN_TOKEN.search(embedded)
        assert not secret_filter.KNOWN_TOKEN.search(prefixless)
        # Both go through the combined redactor.
        assert "p4ssw0rdLongEnough" not in redact_secrets(embedded)
        assert _AWS_SECRET not in redact_secrets(prefixless)

    def test_an_embedded_url_credential_keeps_the_url_readable(self):
        """The ://user:pass@ entry matches delimiters that belong to the URL.

        Replacing the whole span would eat the scheme separator and the host
        boundary, leaving a line that no longer reads as a URL -- which costs
        the reader the host they were trying to debug against.
        """
        out = redact_secrets("connecting to postgres://trainer:s3cr3tLongEnough@db.internal:5432/mlflow")
        assert "s3cr3tLongEnough" not in out
        assert out.endswith("@db.internal:5432/mlflow")
        assert "postgres://" in out


class TestOrdinaryOutputIsUntouched:
    """The cost on a normal line has to be exactly zero.

    Measured over 108,679 lines of real Primus logs, redact_secrets changes
    none of them. These are the shapes that make that true and that an
    over-eager future edit would break first.
    """

    @pytest.mark.parametrize(
        "line",
        [
            "[TRAIN] step 10 loss 0.4213 lr 5.00e-05 grad_norm 1.02 step_time_ms 412.3",
            "[Patch] Executing patches: backend=automodel, phase=before_train",
            "wrapping FSDPFluxSingleTransformerBlock with PrimusBlockCheckpointing",
            "Initialized AutoModelPretrainTrainer",
            "  model.pretrained_model_name_or_path : /models/FLUX.1-schnell (str)",
            "PRIMUS_TOKENIZER_PATH=/data/tok/llama3",
            "SLURM_NODELIST=node-[01-08]",
            "PRIMUS_IMAGE_DIGEST=sha256:3f786850e387550fdab836ed7e6dc881de23001b",
            "NCCL_IB_HCA=bnxt_re0,bnxt_re1",
            "  Primus Args     : train pretrain --config examples/automodel/flux.yaml",
        ],
    )
    def test_the_line_is_returned_byte_identical(self, line):
        assert redact_secrets(STAMP + line) == STAMP + line

    def test_a_camelcase_class_name_is_not_mistaken_for_a_token(self):
        """The single reason entropy is not used here.

        _SEGMENT splits on non-alphanumerics, so a CamelCase class name is ONE
        unbroken run over ENTROPY_MIN_LEN, and it scores ABOVE the threshold a
        real credential has to clear. Judging a log line by entropy rewrote
        494 of 12,521 real training-log lines, every one inspected a
        false positive.
        """
        for name in ("FluxTransformer2DModel", "FSDPFluxSingleTransformerBlock"):
            assert len(name) >= secret_filter.ENTROPY_MIN_LEN
            assert secret_filter.shannon_entropy(name) >= secret_filter.ENTROPY_MIN_BITS
            assert redact_secrets(name) == name, "entropy must not be consulted here"

    def test_a_secretish_name_with_a_numeric_value_is_left_alone(self):
        """names_a_credential matches as a substring on purpose, so "TOKEN"
        fires on max_text_tokens. Where that name is a PARAM's own name the
        over-match is acceptable, because a dropped param is visible. Rewriting
        a log line is not, so here the VALUE has to agree as well. This exact
        message accounted for all 78 rewrites the name test produced on real
        logs before the guard existed.
        """
        line = "[Ideogram4Cache] max_text_tokens=-1 pads to the per-batch maximum"
        assert redact_secrets(line) == line

    @pytest.mark.parametrize(
        "value", ["-1", "0", "128", "0.9", "1e-5", "true", "False", "None", "null", "[]"]
    )
    def test_no_configuration_literal_is_ever_redacted(self, value):
        line = f"some_secret_key={value}"
        assert redact_secrets(line) == line

    def test_a_real_secret_under_the_same_name_is_still_caught(self):
        """The guard must narrow the name test, not disable it."""
        assert REDACTED in redact_secrets(f"some_secret_key={_AWS_SECRET}")


class TestItRewritesSpansNotSegments:
    """Both passes replace a WHOLE span, never a segment.

    Replacing only the offending segment leaks the rest: a credential split on
    "-" keeps its other halves. So a pass takes an assignment's entire value,
    or an entire issuer-prefixed match, and never looks inside one.
    """

    def test_a_multi_segment_value_is_removed_whole(self):
        """The exact bypass shape: a credential whose separators would have cut
        it into segments, each judged on its own."""
        secret = "-".join(("abc", "123_def", "456_ghi", "789_jkl"))
        out = redact_secrets(f"MY_API_KEY={secret}")
        for fragment in secret.split("-") + secret.split("_"):
            assert fragment not in out, fragment

    def test_a_quoted_value_loses_everything_up_to_whitespace(self):
        """Shell quoting is the ordinary way a credential reaches a command
        line, and it is what defeated the param-side escalation."""
        out = redact_secrets(f"--token '{_AWS_SECRET}'")
        assert _AWS_SECRET not in out

    def test_the_param_side_contract_is_untouched(self):
        """secret_filter must still expose no rewriting API.

        This module exists so that its all-or-nothing contract stays literally
        true; if that ever stops being the reason, this test says so.
        """
        assert not hasattr(secret_filter, "REDACTED")
        assert not hasattr(secret_filter, "redact_secrets")


class TestEdgeCases:
    def test_empty_and_whitespace_are_returned_unchanged(self):
        for text in ("", "\n", "   \n"):
            assert redact_secrets(text) == text

    def test_the_trailing_newline_survives(self):
        """Callers write the result straight back to a file; eating the newline
        would join two log records into one."""
        out = redact_secrets(f"HF_TOKEN={_HF_TOKEN}\n")
        assert out.endswith("\n")
        assert out.count("\n") == 1

    def test_several_credentials_on_one_line_all_go(self):
        out = redact_secrets(f"env HF_TOKEN={_HF_TOKEN} GH={_GITHUB_PAT}")
        assert _HF_TOKEN not in out and _GITHUB_PAT not in out

    def test_a_bare_word_after_a_secretish_word_is_not_redacted(self):
        """The dashed form is matched only WITH its dashes. Without that, any
        two adjacent words would pair, and prose containing "key" would eat the
        word after it."""
        line = "the key insight is that batching helps"
        assert redact_secrets(line) == line

    def test_the_marker_is_greppable_and_says_who_wrote_it(self):
        """A reader who finds it in an artifact needs to know it is ours and
        not part of the run's own output."""
        assert "primus" in REDACTED.lower()
        assert re.search(r"redact", REDACTED, re.IGNORECASE)


class TestTheFastPathIsEquivalent:
    """redact_secrets gates the assignment pass on a cheap substring search.

    Sound only because the erasure inside names_a_credential cannot create a
    match the raw text lacked: the sole false friend, TOKENIZ, CONTAINS
    "TOKEN". The gate is the kind of optimisation that silently stops
    redacting, so the argument is pinned.
    """

    @staticmethod
    def _ungated(text):
        """What the function did before the gate, inlined."""
        from primus.core.utils import log_redact as lr

        def by_name(match):
            name = match.group("name") or match.group("flag") or ""
            if not (lr.names_a_credential(name) and lr._named_by_a_credential(name)):
                return match.group(0)
            named = match.group("name") is not None
            value = match.group("value") if named else match.group("flagvalue")
            if lr._NON_SECRET_VALUE.match(value):
                return match.group(0)
            separator = match.group("sep") if named else match.group("flagsep")
            return f"{name}{separator}{lr.REDACTED}"

        return lr.KNOWN_TOKEN.sub(lr._redact_known_token, lr._ASSIGNMENT.sub(by_name, text))

    @pytest.mark.parametrize(
        "line",
        [
            f"HF_TOKEN={_HF_TOKEN}",
            f"AWS_SECRET_ACCESS_KEY={_AWS_SECRET}",
            "MLFLOW_TRACKING_PASSWORD=hunter2-correct-horse",
            "max_text_tokens=-1 pads to the per-batch maximum",
            "PRIMUS_TOKENIZER_PATH=/data/tok/llama3",
            "[TRAIN] step 10 loss 0.4213 lr 5.00e-05",
            "Initialized AutoModelPretrainTrainer",
            # Erasure-join cases: removing TOKENIZ leaves a word that DOES match.
            # The raw text must already match, or the gate would skip a line the
            # ungated path would have redacted.
            "TOTOKENIZKEN=abc",
            f"KETOKENIZY={_AWS_SECRET}",
        ],
    )
    def test_gated_and_ungated_agree(self, line):
        assert redact_secrets(line) == self._ungated(line)

    def test_every_false_friend_contains_a_secretish_word(self):
        """Asserted over whatever NAME_FALSE_FRIENDS holds, not today's entry.

        The erasure runs before the name test, so a friend that is not itself
        secretish could expose a word the raw line never contained -- and the
        gate searches the raw line, so it would skip it.
        """
        from primus.core.utils import secret_filter as sf

        friends = [f for f in sf.NAME_FALSE_FRIENDS.pattern.strip("()").split("|") if f]
        assert friends, "NAME_FALSE_FRIENDS must stay a plain alternation for this to be readable"
        for friend in friends:
            assert sf.SECRETISH_NAME.search(friend), f"{friend!r} must itself look secretish"


class TestTheConfigDumpIsActuallyReached:
    """log_dict_aligned PADS its keys, and that is the whole vector.

    It left-aligns every key to the longest in the dict, so only a key tied
    for longest gets a single space before the colon: requiring one reached
    327 of 28,458 config-dump lines. The earlier tests used the single-space form,
    which is how a passing suite sat on a redactor that never saw the format
    it was written for.
    """

    @pytest.mark.parametrize(
        "name,value",
        [
            ("mlflow.tracking_password", "s3cr3t-correct-horse"),
            ("aws_secret_access_key", _AWS_SECRET),
            ("hf_token", _HF_TOKEN),
            ("client_secret", "Xk9-2mQpLw4vRt7yBn1cZd"),
        ],
    )
    def test_a_padded_config_line_is_redacted(self, name, value):
        line = f"  {name:<40} : {value} (str)"
        out = redact_secrets(line)
        assert value not in out, "the padded form is the one log_dict_aligned actually writes"
        assert REDACTED in out

    def test_the_type_annotation_survives_the_redaction(self):
        """log_dict_aligned appends " (type)" to every value. Redacting to the
        end of the line would eat it; redacting one token does not."""
        line = f"  hf_token{' ' * 32} : {_HF_TOKEN} (str)"
        assert redact_secrets(line).endswith(" (str)")

    @pytest.mark.parametrize(
        "line",
        [
            "Note: see the docs for details",
            "connecting to http://host:8080/api",
            "  tracking_uri                             : http://host:8080",
            "INFO     : starting up",
            "  learning_rate                            : 0.0001",
            "  max_text_tokens                          : -1",
            "elapsed 12:30:05 since start",
        ],
    )
    def test_padding_tolerance_does_not_widen_onto_ordinary_lines(self, line):
        """Requiring a space AFTER the colon is what keeps this off a port
        number and a clock. The name test keeps it off 'Note' and 'INFO'."""
        assert redact_secrets(line) == line


class TestWholeTokensAreReplaced:
    """A partial replacement is worse than none: it leaves a fragment of the
    credential next to a marker that claims the line was handled."""

    def test_a_jwt_loses_its_signature_too(self):
        """KNOWN_TOKEN's JWT entry stops at the third dot, which is right for a
        yes/no verdict and wrong for a span replacement -- the signature would
        survive, stranded after the marker.
        """
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1g"
        out = redact_secrets(f"id_token {jwt}")
        assert out == f"id_token {REDACTED}"
        for part in jwt.split("."):
            assert part not in out

    def test_a_jwt_inside_a_sentence_keeps_the_sentence(self):
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.SIGNATUREPART123"
        out = redact_secrets(f"auth failed for {jwt} after 3 tries")
        assert out == f"auth failed for {REDACTED} after 3 tries"


class TestAFlagValueIsNotAnotherFlag:
    """``--flag VALUE`` takes the next token, so a boolean flag followed by
    another flag would redact the FLAG -- destroying an argument that was never
    a secret and making the command line unreadable."""

    @pytest.mark.parametrize(
        "line",
        [
            "--api-key --verbose --out /x",
            "--token --steps 12",
            "running: train.py --password --dry-run",
        ],
    )
    def test_a_following_flag_is_left_alone(self, line):
        assert redact_secrets(line) == line

    def test_a_real_value_after_the_flag_is_still_redacted(self):
        """The guard must not cost the case the branch exists for."""
        out = redact_secrets("running: train.py --api-key hunter2-correct-horse --steps 12")
        assert "hunter2-correct-horse" not in out
        assert "--steps 12" in out


class TestAnAuthSchemeDoesNotShieldTheCredential:
    """``Authorization : Basic <creds>`` -- the value is two tokens.

    ``\\S+`` alone replaces the SCHEME and leaves the credential beside a
    marker asserting the line was scrubbed, which is worse than not matching:
    a reader who sees the marker stops looking.
    """

    @pytest.mark.parametrize("scheme", ["Basic", "Bearer", "Token", "bearer", "BASIC"])
    def test_the_credential_after_the_scheme_goes(self, scheme):
        secret = "dXNlcjpwYXNzd29yZA=="
        out = redact_secrets(f"Authorization : {scheme} {secret}")
        assert secret not in out
        assert REDACTED in out

    def test_the_scheme_word_is_kept(self):
        """It is not secret, and "Bearer <redacted>" tells someone debugging a
        401 which scheme was in play."""
        assert redact_secrets("Authorization : Bearer abc123def456") == f"Authorization : Bearer {REDACTED}"

    def test_the_padded_header_form_works_too(self):
        out = redact_secrets(f"  authorization{' ' * 20} : Basic c2VjcmV0dmFsdWU=")
        assert "c2VjcmV0dmFsdWU=" not in out

    def test_a_flag_carrying_a_scheme_is_handled(self):
        out = redact_secrets("curl --header-auth Bearer tok_abcdef123456 --verbose")
        assert "tok_abcdef123456" not in out
        assert "--verbose" in out

    def test_an_ordinary_two_word_value_is_untouched_by_this(self):
        """Only a known scheme consumes a second token; the general multi-word
        case stays \\S+ on purpose, so this must not widen into it."""
        assert redact_secrets("api_key : Alice Smith") == f"api_key : {REDACTED} Smith"


class TestAValueIsNeverTheNextFlag:
    """Both branches, not just the dashed one."""

    @pytest.mark.parametrize(
        "line",
        ["cmd --token= --next /x", "cmd --api-key = --verbose", "--password --dry-run"],
    )
    def test_an_empty_assignment_does_not_eat_the_next_flag(self, line):
        assert redact_secrets(line) == line


class TestShippedConfigKeysKeepTheirValues:
    """The name pass must not rewrite ordinary configuration.

    Every tracked run writes the resolved config into rank 0's info.log, so a
    key merely CONTAINING a credential word lost its value in the artifact.
    Each name below is one this repo ships or a launcher argument it defines.
    """

    @pytest.mark.parametrize(
        "name,value",
        [
            ("moe_token_dispatcher_type", "alltoall"),  # deepseek_v2/v4_base.yaml
            ("moe_token_drop_policy", "probs"),  # diffusion_model.yaml
            ("master_addr_env_key", "MASTER_ADDR"),  # launcher/parser.py
            ("num_nodes_env_key", "NNODES"),  # launcher/parser.py
            ("node_rank_env_key", "NODE_RANK"),
            ("master_port_env_key", "MASTER_PORT"),
            ("gpus_per_node_env_key", "GPUS_PER_NODE"),
            ("caption_key", "json.prompt"),  # text_to_image_2m_10k.yaml
            ("image_key", "jpg"),
            ("key_proj", "device"),  # qwen3_30B_A3B
            ("PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE", "1"),
            ("tokenizer_type", "HuggingFaceTokenizer"),
        ],
    )
    def test_a_real_config_key_survives(self, name, value):
        line = f"  {name:<40} : {value} (str)"
        assert redact_secrets(line) == line, "a shipped config value must reach the artifact intact"

    @pytest.mark.parametrize(
        "name,value",
        [
            ("hf_access_token", _HF_TOKEN),
            ("wandb_key", "0123456789abcdef" + "0123456789abcdef" + "01234567"),
            ("aws_secret_access_key", _AWS_SECRET),
            ("mlflow.tracking_password", "s3cr3t-correct-horse"),
            ("client_secret", "Xk9-2mQpLw4vRt7yBn1cZd"),
            ("Authorization", "Bearer abc123def456ghi"),
        ],
    )
    def test_a_real_credential_key_is_still_caught(self, name, value):
        """The narrowing must not cost the names the pass exists for."""
        line = f"  {name:<40} : {value} (str)"
        assert value not in redact_secrets(line)

    def test_the_word_must_be_the_final_component(self):
        """'token' in the middle names what the setting is ABOUT; at the end it
        names what the value IS."""
        assert mlflow_redact._named_by_a_credential("hf_access_token")
        assert not mlflow_redact._named_by_a_credential("moe_token_dispatcher_type")

    def test_key_alone_is_not_enough(self):
        """'key' is a dict field, an env var name and a projection tensor far
        more often than a credential, so it needs a qualifier."""
        assert mlflow_redact._named_by_a_credential("api_key")
        assert not mlflow_redact._named_by_a_credential("caption_key")
        assert not mlflow_redact._named_by_a_credential("master_addr_env_key")

    def test_a_list_value_is_not_half_rewritten(self):
        """'authors : [a, b]' must not become '<redacted> b]' -- structurally
        broken AND still showing the tail."""
        line = "  authors                                  : [alice, bob]"
        assert redact_secrets(line) == line


class TestTheAssignmentPatternDoesNotBacktrackQuadratically:
    """A greedy name quantifier retried at every offset of a long unbroken run.

    A line with both a secretish word and a multi-kilobyte run that forms no
    assignment backtracks O(n^2). Unlikely -- commas and slashes break the run
    -- but this runs per line over every uploaded log at teardown.
    """

    def test_a_long_unbroken_run_stays_linear(self):
        import time

        def elapsed(n):
            line = "token present but " + ("a" * n)
            start = time.perf_counter()
            redact_secrets(line)
            return time.perf_counter() - start

        elapsed(2000)  # warm
        small, large = elapsed(2000), elapsed(8000)
        # Quadratic would be ~16x for 4x the input; linear is ~4x. Assert well
        # inside that gap so the test is about the complexity class, not the
        # machine it runs on.
        assert large < small * 9, f"{small:.4f}s -> {large:.4f}s looks quadratic"

    def test_the_bound_is_larger_than_any_real_name(self):
        """129 characters. A credential name is tens, not hundreds."""
        name = "a" * 120 + "_token"
        assert redact_secrets(f"{name} = hunter2-correct-horse") != f"{name} = hunter2-correct-horse"

    def test_a_name_past_the_bound_matches_its_last_128_characters(self):
        """A name longer than the bound is not skipped -- the pattern simply
        starts later in it, matching a 128-character suffix.

        That is the better outcome and worth pinning exactly: the name is
        reproduced whole and only the value is replaced, so an absurdly long
        key neither escapes redaction nor loses its prefix.
        """
        name = "a" * 400 + "_token"
        out = redact_secrets(f"{name} = hunter2-correct-horse")
        assert out == f"{name} = {REDACTED}"


class TestCredentialNamesWithoutUnderscores:
    """A name can be written three ways, and two had no boundary to split on.

    The acronym run in ``APIKey`` (no lowercase before the capital) and the
    boundaryless ``apikey`` / ``AUTHTOKEN`` both stayed one part and were
    rejected. These are the standard Java, boto and env-var spellings, and the
    shape pass does not cover them -- an AWS secret key has no issuer prefix.
    """

    @pytest.mark.parametrize(
        "name",
        [
            "APIKey",  # Java
            "AWSSecretKey",  # boto
            "apiKey",  # camelCase
            "API_KEY",  # env var
            "apikey",  # no boundary at all
            "APIKEY",
            "AUTHTOKEN",
            "authtoken",
            "accesstoken",
            "ClientSecret",
            "OAuthToken",
        ],
    )
    def test_the_credential_is_redacted(self, name):
        secret = "sw0rdf1sh-not-a-real-one"
        out = redact_secrets(f"{name}={secret}")
        assert secret not in out, f"{name} is a standard spelling and must be caught"

    @pytest.mark.parametrize(
        "name",
        ["monkey", "authors", "compat", "TraceKeys.TimeEnd", "key_frames", "Trace", "turnkey"],
    )
    def test_a_word_merely_ENDING_in_one_is_not_a_credential(self, name):
        """The suffix test is where an over-match would come back, so the words
        it must not fire on are pinned alongside the ones it must."""
        line = f"{name} = Alice"
        assert redact_secrets(line) == line

    def test_key_still_needs_its_qualifier_when_fused(self):
        """'monkey' ends in 'key' and 'mon' is not a qualifier; 'apikey' ends in
        'key' and 'api' is. The fused form keeps the same rule as api_key."""
        assert mlflow_redact._named_by_a_credential("apikey")
        assert not mlflow_redact._named_by_a_credential("monkey")

    def test_an_acronym_run_splits(self):
        parts = [p for p in mlflow_redact._NAME_PARTS.split("AWSSecretKey") if p]
        assert parts == ["AWS", "Secret", "Key"]


class TestTheFastGatesAreEquivalent:
    """Both gates are optimisations, and an optimisation that silently stops
    redacting is the worst thing in this module."""

    def test_the_words_are_derived_from_the_pattern(self):
        """Taken from SECRETISH_NAME itself, so the two cannot drift."""
        from primus.core.utils.secret_filter import SECRETISH_NAME

        assert set(mlflow_redact._SECRETISH_WORDS) == {
            w.lower() for w in SECRETISH_NAME.pattern.strip("()").split("|")
        }

    def test_a_non_literal_pattern_disables_the_shortcut(self, monkeypatch):
        """Equivalence holds only for a pure alternation of literals. If
        secret_filter ever writes something else, the pass must run on every
        line -- slower, never less redacted."""
        assert mlflow_redact._PURE_LITERAL_ALTERNATION.match("(TOKEN|SECRET|KEY)")
        for not_literal in [r"(TOKEN|SECRE.)", r"(TOKEN|KEY\w+)", r"(TOKEN|[SK]EY)"]:
            assert not mlflow_redact._PURE_LITERAL_ALTERNATION.match(not_literal)

    @staticmethod
    def _known_token_heads():
        """Every literal prefix a KNOWN_TOKEN alternative can begin with.

        Pulled from the pattern rather than listed, which is the point: a
        sample per alternative pins today's set, not the correspondence to
        KNOWN_TOKEN, so a maintainer adding an issuer prefix keeps a green
        suite while the prefilter quietly stops covering it.
        """
        from primus.core.utils.secret_filter import KNOWN_TOKEN

        body = KNOWN_TOKEN.pattern.strip().lstrip("(").rstrip(")")
        alternatives = [
            re.sub(r"\s*#.*$", "", alt).strip() for alt in re.split(r"\n\s*\|", body) if alt.strip()
        ]
        heads = []
        for alt in alternatives:
            prefixes = [""]
            for token in re.finditer(r"\[([^\]]+)\]|\(([^)]+)\)|(.)", alt):
                klass, group, literal = token.groups()
                if literal and literal not in "\\^$.|?*+{}":
                    prefixes = [p + literal for p in prefixes]
                    continue
                if klass and "-" not in klass:  # a small explicit class
                    prefixes = [p + c for p in prefixes for c in klass]
                    continue
                if group and "|" in group and not any(c in group for c in "[]\\"):
                    prefixes = [p + g for p in prefixes for g in group.split("|")]
                    continue
                break  # a quantifier or character range: the literal head ends
            heads.append((alt, prefixes))
        return heads

    def test_every_known_token_alternative_is_covered_by_a_mark(self):
        """The correspondence, not a sample of it.

        The prefilter skips KNOWN_TOKEN.sub, so an alternative whose prefix no
        mark matches silently stops being redacted in logs while the param path
        still catches it. This fails when secret_filter gains such an entry.
        """
        heads = self._known_token_heads()
        assert len(heads) >= 7, f"only parsed {len(heads)} alternatives; the extractor broke"
        for alt, prefixes in heads:
            assert prefixes and all(prefixes), f"no literal head parsed from {alt!r}"
            for prefix in prefixes:
                low = prefix.lower()
                assert any(
                    low.startswith(mark) or mark.startswith(low) for mark in mlflow_redact._KNOWN_TOKEN_MARKS
                ), f"{alt!r} can begin {prefix!r}, which no mark in _KNOWN_TOKEN_MARKS covers"

    def test_a_sample_of_each_shape_is_still_redacted(self):
        """The correspondence check is static; this one runs the function."""
        body = "abcdefghijklmnopqrstuvwxyz0123456789"
        for value in [
            "dapi" + "0123456789abcdef0123456789abcdef",
            "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxIn0." + "SIGNATUREPART1",
            "https://alice:" + "s3cr3t" + "@mlflow.internal/api",
            "gh" + "p_" + body,
            "gh" + "o_" + body,
            "gh" + "u_" + body,
            "gh" + "s_" + body,
            "github" + "_pat_" + body[:28],
            "hf" + "_" + body,
            "AKIA" + "IOSFODNN7EXAMPLE",
            "ASIA" + "IOSFODNN7EXAMPLE",
        ]:
            assert REDACTED in redact_secrets(f"saw {value} here"), value

    def test_the_redaction_marker_carries_no_mark(self):
        """``low`` is not recomputed after the name pass, which is only safe
        because REDACTED cannot introduce a mark."""
        low = REDACTED.lower()
        assert not any(mark in low for mark in mlflow_redact._KNOWN_TOKEN_MARKS)


class TestACredentialNestedInAValue:
    """``_ASSIGNMENT`` spans ``name sep value``, so ``re.sub`` resumes AFTER it.

    A credential inside the value was therefore never examined -- and the
    vector this module exists for is exactly that shape, since
    ``tracking_uri : https://host/api?token=...`` has an innocuous outer name.
    ``KNOWN_TOKEN`` covers the ``://user:pass@`` form; nothing covered the
    query form.
    """

    @pytest.mark.parametrize(
        "line,secret",
        [
            ("  tracking_uri   : https://mlflow.host/api?token=AbCdEf1234567890", "AbCdEf1234567890"),
            ("  registry_uri   : https://host/p?api_key=supersecret12345", "supersecret12345"),
            ("  cmd            : train.py --db-url=https://h/?password=pw123xyz", "pw123xyz"),
            ("  env            : PRIMUS_X=--api-key=hunter2correct", "hunter2correct"),
        ],
    )
    def test_the_inner_credential_is_redacted(self, line, secret):
        out = redact_secrets(line)
        assert secret not in out, "the outer name is innocuous, so only the inner one can catch it"
        assert REDACTED in out

    def test_the_outer_value_is_otherwise_preserved(self):
        """Only the inner value goes; the URL around it still reads as one."""
        out = redact_secrets("  tracking_uri   : https://mlflow.host/api?token=AbCdEf1234567890")
        assert "https://mlflow.host/api?token=" in out

    @pytest.mark.parametrize(
        "line",
        [
            "  moe_token_dispatcher_type    : alltoall",
            "  caption_key                  : json.prompt",
            "  authors                      : [alice, bob]",
            "  master_addr_env_key          : MASTER_ADDR",
            "  max_text_tokens              : -1",
        ],
    )
    def test_ordinary_config_is_untouched_by_the_recursion(self, line):
        """Measured before taking it: 0 of the 1,951 keys this repo ships lose
        a value to the inner pass."""
        assert redact_secrets(line) == line

    def test_it_descends_exactly_one_level(self):
        """One level is a query string. Unbounded recursion on ``\\S+`` values
        would be a different cost model, and nothing needs it."""
        import inspect

        source = inspect.getsource(mlflow_redact._by_name)
        assert "inner=True" in source, "the inner call must be marked as such"
        assert source.count("if not inner:") == 1

    def test_the_matcher_is_not_a_closure(self):
        """_by_name refers to itself, so as a nested def it becomes a closure
        and redact_secrets builds a cell for it on every line it scrubs. At
        module scope it does not."""
        assert "_by_name" not in redact_secrets.__code__.co_cellvars


class TestBothSeparatorBranchesAllowPadding:
    """``=`` allowed trailing whitespace and ``:`` allowed exactly one space.

    An asymmetry inside one alternation, not a declared boundary -- and the
    padded-after-colon form is written in dozens of places in Primus itself
    (``f"Total parameters:     {n}"``), so it is not a third-party-only shape.
    """

    @pytest.mark.parametrize(
        "line,secret",
        [
            ("PASSWORD:  hunter2correct", "hunter2correct"),
            ("  api_key:     abc123secret", "abc123secret"),
            ("  some_password  :  s3cr3tvalue", "s3cr3tvalue"),
            ("  client_secret:\tXk9mQpLw4vRt7y", "Xk9mQpLw4vRt7y"),
        ],
    )
    def test_a_padded_colon_is_matched(self, line, secret):
        assert secret not in redact_secrets(line)

    @pytest.mark.parametrize(
        "line",
        [
            "connecting to http://host:8080/api",
            "elapsed 12:30:05 since start",
            "  lr                     : 0.001",
            "Note: see the docs for details",
            "  Total parameters:     1,234,567",
            "  Encoding:       utf-8",
            "  moe_token_dispatcher_type:     alltoall",
            "  caption_key:      json.prompt",
        ],
    )
    def test_what_the_space_requirement_excludes_is_still_excluded(self, line):
        """Requiring a space AFTER the colon is what keeps this off a port
        number and a clock; relaxing it to one-or-more must not cost that."""
        assert redact_secrets(line) == line
