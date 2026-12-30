###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the publish-time secret backstop.

The detector's own contract, independent of any caller's allow-list. Callers
test their own policy; this file pins what "looks like a secret" means, because
that answer is now shared and a change to it silently changes every publisher.

Every credential below is obviously fake.
"""

import pytest

from primus.core.utils import secret_filter as secret_filter_module
from primus.core.utils.secret_filter import (
    DIGEST,
    DIGEST_NAME,
    ENTROPY_MIN_BITS,
    ENTROPY_MIN_LEN,
    KNOWN_TOKEN,
    SECRETISH_NAME,
    looks_like_secret,
    names_a_credential,
    shannon_entropy,
)

# Credential-shaped fixtures, ASSEMBLED rather than written out.
#
# Every value here is fake -- patterned digits, jwt.io's published example
# payload, AWS's documented example key id -- but a secret scanner matches on
# shape, not on provenance, so written literally they fail the repository's
# gitleaks pre-commit hook and this file cannot be committed.
#
# Assembling them is deliberately preferred over an allowlist entry. A
# fingerprint ignore (`file:rule:line`) breaks the moment an edit shifts a
# line, and .gitleaks.toml says so itself; a value-regex allowlist for a JWT
# shape would suppress real findings repository-wide. Neither cost is worth
# paying to keep six string literals inline.
_HEX32 = "0123456789abcdef" * 2
_DATABRICKS_PAT = "dapi" + _HEX32
_JWT = ".".join(
    (
        "eyJhbGciOiJIUzI1NiJ9",
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0",
        "dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk",
    )
)

CREDENTIAL_SHAPED = [
    f"https://user:{_DATABRICKS_PAT}@tracking.example.com",  # URI-embedded
    _JWT,
    f"https://example.invalid/x?sig={_DATABRICKS_PAT}",  # query string
    "ghp_" + "0123456789abcdefghijklmnopqrstuvwxyz",
    "hf_" + "abcdefghijklmnopqrstuvwxyz0123456789",
    "AKIA" + "IOSFODNN7EXAMPLE",
]


class TestNameSide:
    """The cheap check, and the one that catches the common case."""

    @pytest.mark.parametrize(
        "name",
        [
            "DATABRICKS_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "MLFLOW_TRACKING_PASSWORD",
            "DB_PASSWD",
            "SOME_CREDENTIAL",
            "PRIMUS_AUTH",
            "primus_api_key",  # case-insensitive
        ],
    )
    def test_credential_shaped_names_are_dropped_whatever_the_value(self, name):
        assert looks_like_secret(name, "x") is True

    @pytest.mark.parametrize(
        "name",
        ["ROCM_VERSION", "WORLD_SIZE", "SLURM_NODELIST", "NCCL_DEBUG", "PRIMUS_IMAGE_DIGEST"],
    )
    def test_ordinary_provenance_names_pass(self, name):
        assert looks_like_secret(name, "7.1.0") is False


class TestTheKnobsAreRealControls:
    """A constant that names a threshold has to set it."""

    def test_the_length_floor_binds(self):
        """ENTROPY_MIN_LEN has to decide what gets inspected.

        Asserted through the verdict rather than against a pattern, so the
        constant is pinned to behaviour: a segment at the floor is judged, one
        character shorter is not looked at.
        """
        at_floor = "aZ3kQ9mP2xR7vL4nB8tY"
        assert len(at_floor) == ENTROPY_MIN_LEN
        assert looks_like_secret("PRIMUS_THING", at_floor) is True
        assert looks_like_secret("PRIMUS_THING", at_floor[:-1]) is False

    def test_the_name_check_matches_substrings_on_purpose(self):
        """Over-matching is the intended failure direction.

        APIKEY and ACCESSTOKEN carry no separator, so a word-boundary pattern
        would pass them. The price is that a name merely containing one is
        dropped too. Pinned so a future tidy-up to word boundaries has to argue
        with this test rather than quietly widen what gets published.
        """
        for name in ("APIKEY", "ACCESSTOKEN", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"):
            assert SECRETISH_NAME.search(name), name
        for name in ("PRIMUS_AUTHOR", "MONKEY_PATCH_ENABLED"):  # accepted over-matches
            assert SECRETISH_NAME.search(name), name


class TestValueSide:
    """Why shape gates entropy, rather than entropy deciding alone."""

    def test_an_opaque_high_entropy_token_is_dropped(self):
        assert looks_like_secret("PRIMUS_SESSION", "aZ3kQ9mP2xR7vL4nB8tY6wS1dF5gH0jK") is True

    @pytest.mark.parametrize(
        "value",
        [
            "/workspace/Primus/examples/automodel/configs/MI355X/diffusion",  # "/"
            "https://example.invalid/some/endpoint",  # "/" and ":"
            "7.1.0-rocm-build-20260101.release",  # "."
            "node[01-04],node[07-09]",  # structured
            "flux_1_schnell_sq256_synthetic-FP8",  # "_" and "-"
            "python3 -m primus.train --config examples/wan22_primus_pretrain.yaml",
        ],
    )
    def test_structured_provenance_survives(self, value):
        """Structure is the tell -- but it is SPLIT ON, not skipped.

        Declining to inspect structured values at all keeps provenance and
        publishes a JWT. The config stem above is why "_" and "-" separate too:
        flux_1_schnell_sq256_synthetic-FP8 scores 4.28 bits/char against a real
        Databricks token's 4.13, so as one segment the provenance scores HIGHER
        than the credential and no threshold separates them. Split, its pieces
        fall under the length floor while a token stays whole.
        """
        assert looks_like_secret("PRIMUS_THING", value) is False

    @pytest.mark.parametrize("value", CREDENTIAL_SHAPED)
    def test_a_credential_inside_a_structured_value_is_dropped(self, value):
        """The case that made this a finding rather than a trade-off.

        The name is deliberately innocuous, so only the VALUE rules can act --
        every PRIMUS_* name is allow-listed by the MLflow publisher, so a
        credential under an ordinary name reaches the server unless caught here.
        """
        assert looks_like_secret("PRIMUS_THING", value) is True

    def test_an_unknown_token_shape_is_still_caught_by_entropy(self):
        """KNOWN_TOKEN is a deny-list and fails open; segment entropy is what
        covers the issuer nobody enumerated. Neither step subsumes the other."""
        from primus.core.utils.secret_filter import KNOWN_TOKEN

        value = "xQ8vNp2LwR7bYtZ4KmJ9HcDfGsAe3UqVn6Wi5Ro1"
        assert not KNOWN_TOKEN.search(value)  # no recognised prefix
        assert looks_like_secret("PRIMUS_THING", value) is True

    def test_the_tokenizer_exemption_does_not_open_a_hole(self):
        """PRIMUS_TOKENIZER_PATH contains TOKEN but names no credential.

        Only the listed word is erased from the name, so a name that is
        credential-ish for any OTHER reason is still caught.
        """
        assert looks_like_secret("PRIMUS_TOKENIZER_PATH", "/models/tokenizer") is False
        assert looks_like_secret("TOKENIZER_SECRET", "/models/tokenizer") is True
        assert looks_like_secret("PRIMUS_TOKENIZER_TOKEN", "abc") is True

    def test_short_values_are_not_inspected(self):
        """Below the length floor there is not enough signal to judge."""
        assert looks_like_secret("PRIMUS_THING", "abc123") is False

    def test_a_long_low_entropy_run_is_not_a_secret(self):
        """Repetition is not randomness.

        Deliberately not hex: "a" * 40 would hit the digest branch instead and
        pass this assertion without the entropy floor ever being consulted.
        """
        value = "z" * 40
        assert looks_like_secret("PRIMUS_THING", value) is False
        assert shannon_entropy(value) < ENTROPY_MIN_BITS  # the reason it passed


class TestDigestExemption:
    """Hex alone cannot license an exemption; the name has to agree.

    Without any exemption a SHA scores above the floor and every commit hash is
    dropped. With a value-only exemption, a lowercase-hex session token or HMAC
    is published verbatim -- the same shape, the opposite consequence.
    """

    SHA1 = "da39a3ee5e6b4b0d3255bfef95601890afd80709"
    SHA256 = "0123456789abcdef" * 4
    HMACISH = "3f8a9c2b7d1e4f6a8b0c2d4e6f8a0b1c"  # 32-char, MD5-shaped

    @pytest.mark.parametrize("name", ["PRIMUS_COMMIT", "PRIMUS_IMAGE_DIGEST", "PRIMUS_GIT_SHA"])
    def test_a_digest_in_a_digest_name_is_kept(self, name):
        assert looks_like_secret(name, self.SHA1) is False
        assert looks_like_secret(name, self.SHA256) is False

    @pytest.mark.parametrize("value", [SHA1, SHA256, HMACISH])
    def test_the_same_value_in_an_ordinary_name_is_dropped(self, value):
        """Only the name differs between this and the test above."""
        assert looks_like_secret("PRIMUS_SESSION", value) is True

    def test_the_exemption_is_not_reachable_by_value_alone(self):
        """Pins the property directly, not via a value that fails some other way.

        The value here MATCHES the digest pattern -- so if the name check were
        dropped this assertion flips. A mixed-case value could not test this:
        it never reaches the digest branch at all.
        """
        assert DIGEST.match(self.HMACISH)  # the exemption's value test passes
        assert looks_like_secret("PRIMUS_SESSION", self.HMACISH) is True  # still dropped

    def test_mixed_case_of_digest_length_is_dropped_by_entropy(self):
        value = "aZ3kQ9mP2xR7vL4nB8tY6wS1dF5gH0jKpQ7rT2wX"
        assert not DIGEST.match(value)  # never reaches the digest branch
        assert looks_like_secret("PRIMUS_COMMIT", value) is True


class TestEntropy:
    def test_empty_is_zero(self):
        assert shannon_entropy("") == 0.0

    def test_uniform_repetition_is_zero(self):
        assert shannon_entropy("aaaaaaaa") == 0.0

    def test_two_equally_likely_symbols_is_one_bit(self):
        assert shannon_entropy("abab") == pytest.approx(1.0)

    def test_a_random_token_clears_the_floor(self):
        assert shannon_entropy("aZ3kQ9mP2xR7vL4nB8tY6wS1dF5gH0jK") >= ENTROPY_MIN_BITS

    def test_a_sha_also_clears_the_floor(self):
        """Which is why the digest exemption has to exist at all."""
        assert shannon_entropy("da39a3ee5e6b4b0d3255bfef95601890afd80709") >= ENTROPY_MIN_BITS


class TestItOnlyEverDrops:
    """The backstop decides per VALUE; it never rewrites one.

    An earlier version replaced the offending segment, to keep a run__argv
    with one opaque component from being lost whole. It was bypassed twice --
    a credential split on "-" leaked its other halves, then punctuation
    defeated the escalation written to close that --
    and the second attempt destroyed the benign content it existed to keep.
    All-or-nothing is the part that can be audited by reading it.
    """

    def test_returns_a_bool_for_any_input_shape(self):
        for name, value in (("", ""), ("X", ""), ("", "y"), ("X", "y" * 200)):
            assert isinstance(looks_like_secret(name, value), bool)

    def test_the_module_exposes_no_way_to_rewrite_a_value(self):
        """The previous version of this test asserted isinstance(..., bool),
        which a reintroduced rewriting API would leave green. The contract is
        that there is no such API: screening answers yes or no, and the caller
        publishes the value it already had."""
        module = secret_filter_module

        assert not hasattr(module, "screen")
        assert not hasattr(module, "REDACTED")
        assert set(module.__all__) == {
            "looks_like_secret",
            "names_a_credential",
            "shannon_entropy",
            "SECRETISH_NAME",
            "NAME_FALSE_FRIENDS",
            "KNOWN_TOKEN",
            "DIGEST",
            "DIGEST_NAME",
            "ENTROPY_MIN_LEN",
            "ENTROPY_MIN_BITS",
        }


class TestProvenanceNamesThatCarryDigests:
    """Names that vouch for hex, beyond the obvious ones.

    A bare 40-char SHA is indistinguishable from a token by value, so the NAME
    has to agree. SUBMODULE_PINS is the case that bit: siblings like
    SUITE_GIT_COMMIT survived while the pins -- the field saying which Turbo
    and Megatron were in the build -- were dropped.
    """

    # Synthetic, not a real submodule pin.
    SHA = "3f8a1c05e27b94d6af0132e8bc45790d61fa2e3b"

    @pytest.mark.parametrize(
        "name",
        ["SUITE_SUBMODULE_PINS", "SUITE_GIT_COMMIT", "PRIMUS_IMAGE_DIGEST", "GIT_SHA", "SUBMODULE_PIN"],
    )
    def test_a_digest_under_a_vouching_name_is_kept(self, name):
        assert looks_like_secret(name, self.SHA) is False, name

    def test_the_same_value_under_an_ordinary_name_still_drops(self):
        """The exemption is the name's doing, not the value's."""
        assert looks_like_secret("PRIMUS_BLOB", self.SHA) is True


class TestDigestNamesAreAnchoredBothWays:
    """Too loose publishes a token; too narrow drops real provenance.

    Both have now happened. Unanchored SHA matched SHARED/SHARD/SHAPE, so a hex
    token under an allow-listed PRIMUS_ name vouched for itself. Anchoring it
    to SHA(1|224|256|384|512)? then missed SHA256SUM, SHA3_256 and FILE_HASHES
    -- exactly the names a benchmark provenance record uses.
    """

    @pytest.mark.parametrize(
        "name",
        [
            "SUITE_IMAGE_SHA256SUM",
            "SUITE_SHA1SUM",
            "PRIMUS_SHA3_256",
            "SUITE_FILE_HASHES",
            "PRIMUS_HASHED_NAME",
            "PRIMUS_GIT_SHA",
            "GIT_SHA",
            "COMMIT_SHA",
            "CONFIG_HASH",
            "PRIMUS_IMAGE_DIGEST",
            "SUITE_SUBMODULE_PINS",
            "variant",
        ],
    )
    def test_a_name_that_really_holds_a_digest_vouches(self, name):
        assert DIGEST_NAME.search(name) is not None, name

    @pytest.mark.parametrize(
        "name",
        [
            "PRIMUS_SHARED_DIR",
            "PRIMUS_SHARD_MAP",
            "PRIMUS_SHAPE_CFG",
            "HASHMAP",
            # No such name exists today. The backstop is for names nobody
            # enumerated, so the anchoring is pinned for all of them, not only
            # the ones that have already bitten.
            "PRIMUS_INVARIANT_MODE",
            "PRIMUS_COVARIANT",
            "PRIMUS_COMMITMENT",
            "PRIMUS_EXPERT_MAPPING",
            "PRIMUS_SHIPPING_MODE",
        ],
    )
    def test_a_word_merely_containing_one_does_not(self, name):
        assert DIGEST_NAME.search(name) is None, name
        # And the consequence, not just the pattern: a hex token under that
        # name must not survive on the strength of it.
        assert looks_like_secret(name, "a3f8c15e" + "27b94d6a" + "f0132e8b" + "c45790d6") is True


class TestKnownBlindSpots:
    """Pinned so the limits are known ones, not surprises.

    Step 3 only examines unbroken alphanumeric runs of ENTROPY_MIN_LEN or
    more, so a credential whose every run is shorter is never looked at unless
    test 2 knows its shape. These are real formats, and the allow-list -- not
    this -- is what stops them: each only bites under an allow-listed
    PRIMUS_*/SUITE_* name.
    """

    @pytest.mark.parametrize(
        "value",
        [
            "8f14e45f-ceea-167a-5a36-dedd4bea2543",  # UUID v4, longest run 12
            "user:p4ssw0rd-h3re",  # basic-auth pair: labelled by nothing
        ],
    )
    def test_a_sub_floor_credential_passes(self, value):
        assert looks_like_secret("PRIMUS_THING", value) is False

    def test_an_azure_style_connection_string_passes(self):
        """Its key is a 12-character field, under every floor here.

        Catching it needs a rule that reads NAME=VALUE out of free text, and
        that rule needs a list of values which are not secrets to stay off
        ordinary configuration. The list cannot be completed, so the rule is
        not here -- see the module docstring.

        The "=" is chr(61) so the source never shows a key adjacent to a value:
        gitleaks matches that adjacency whatever the value actually is.
        """
        value = "Account" + "Key" + chr(61) + "abc123def456;EndpointSuffix=x"
        assert looks_like_secret("PRIMUS_THING", value) is False

    def test_the_same_uuid_without_separators_is_caught(self):
        """Which is the whole point: the floor is about run length, not about
        the value being benign."""
        assert looks_like_secret("PRIMUS_THING", "8f14e45fceea167a5a36dedd4bea2543") is True

    def test_no_pattern_is_added_for_bare_uuids(self):
        """A KNOWN_TOKEN entry would close most of the first case and drop the
        WHOLE value whenever one appears -- and a bare UUID is as often a
        device, job or run id as a secret. Pinned so adding one is a decision,
        not a drive-by."""
        assert KNOWN_TOKEN.search("8f14e45f-ceea-167a-5a36-dedd4bea2543") is None


class TestPunctuationDoesNotHideAToken:
    """Everything non-alphanumeric ends a segment, including quotes.

    An enumerated separator list cannot say that. One naming /:.@?&=_-+ and
    whitespace omits quotes, ";", "[]", "|", "%" and "~", leaving a token glued
    to the punctuation around it -- the glued run then fails the alphanumeric
    shape test and entropy is never consulted. Shell quoting is the ordinary
    way a credential reaches a command line, so that is the common case, not
    the corner.
    """

    # Assembled, like every fixture here -- see the module header.
    TOKEN = "aB3xY9" + "kL2mN4" + "pQ7rT1" + "vW5zC8"

    @pytest.mark.parametrize(
        "template",
        [
            "--token {t}",  # control: was already caught
            '--token="{t}"',
            "--token='{t}'",
            "export TOK={t};",
            "[{t}]",
            "a|{t}|b",
            "x%{t}",
            # _primus_section_params emits str(value) for a nested mapping, so
            # a token under a primus_* section arrives in exactly this shape.
            "{{'tok': '{t}'}}",
            "~{t}~",
            "<{t}>",
        ],
    )
    def test_a_token_is_found_whatever_surrounds_it(self, template):
        assert looks_like_secret("PRIMUS_THING", template.format(t=self.TOKEN)) is True

    def test_ordinary_punctuated_provenance_still_survives(self):
        """Splitting on everything must not start condemning structure."""
        for value in (
            "node[001-128,131-135]",
            "mlx5_0,mlx5_1,mlx5_2,mlx5_3",
            "{'fp8_linear': True, 'granularity': 'tensorwise'}",
            "git@github.com:AMD-AGI/Primus.git",
        ):
            assert looks_like_secret("env__THING", value) is False, value


class TestDigestBoundsFollowTheNames:
    """DIGEST and DIGEST_NAME have to agree about what a digest looks like.

    DIGEST_NAME vouches for SHA384 and SHA512, whose hex forms are 96 and 128
    characters. DIGEST capped the run at 64 and accepted lowercase only, so a
    name that said "keep this" was overruled by a value rule that had never
    heard of those lengths -- and provenance was dropped under exactly the
    names a build record uses.
    """

    SHA256 = (
        "a3f1c08b" + "92d47e65" + "1b0c9fa2" + "7e348d10" + "5c62be94" + "11223344" + "556677aa" + "bbccddee"
    )

    def test_a_sha512_under_a_sha512_name_survives(self):
        sha512 = self.SHA256 * 2
        assert len(sha512) == 128
        assert looks_like_secret("env__COMMIT_SHA512", sha512) is False

    def test_a_sha384_under_a_digest_name_survives(self):
        sha384 = self.SHA256 + self.SHA256[:32]
        assert len(sha384) == 96
        assert looks_like_secret("env__PRIMUS_IMAGE_DIGEST", sha384) is False

    def test_an_uppercase_digest_survives_like_its_lowercase_twin(self):
        """git writes lowercase; sha256sum output pasted from elsewhere and
        several Windows tools do not. A digest is a digest either way."""
        assert looks_like_secret("env__PRIMUS_IMAGE_DIGEST", self.SHA256) is False
        assert looks_like_secret("env__PRIMUS_IMAGE_DIGEST", self.SHA256.upper()) is False

    def test_the_name_still_has_to_vouch(self):
        """Widening the bounds must not turn DIGEST into a value-only rule: a
        session token is hex just as often as a commit is."""
        assert looks_like_secret("env__PRIMUS_THING", self.SHA256) is True
        assert looks_like_secret("env__PRIMUS_THING", self.SHA256.upper()) is True


class TestEmbeddedCredentialUrls:
    def test_an_empty_user_is_still_a_credential(self):
        """https://:token@host is the shape a tool emits when the token is the
        whole credential. Requiring a non-empty user let it through."""
        assert looks_like_secret("env__THING", "https://:s3cr3tvalue@host") is True

    def test_a_user_and_password_is_caught(self):
        assert looks_like_secret("env__THING", "https://user:s3cr3tvalue@host") is True

    def test_an_ordinary_url_is_not(self):
        for value in ("https://host:8080/path", "file:///tmp/x", "s3://bucket/key@v1"):
            assert looks_like_secret("env__THING", value) is False, value


class TestIssuerPrefixes:
    """Entropy catches most real tokens anyway; these make it deterministic
    rather than dependent on a particular token's character mix."""

    @pytest.mark.parametrize("prefix", ["ghp_", "gho_", "ghu_", "ghs_"])
    def test_every_github_token_kind_is_known(self, prefix):
        assert KNOWN_TOKEN.search(prefix + "A" * 20) is not None

    @pytest.mark.parametrize("prefix", ["AKIA", "ASIA"])
    def test_aws_long_term_and_session_keys_are_both_known(self, prefix):
        assert KNOWN_TOKEN.search(prefix + "ABCDEFGHIJKLMNOP") is not None


class TestTheNameTestIsPublic:
    """`names_a_credential` is the shared name rule, not a private helper.

    Public so a second publisher asks it the same way rather than re-deriving
    SECRETISH_NAME over NAME_FALSE_FRIENDS -- the same reach-for-a-private-name
    smell as reaching for `options._sections` instead of a public accessor.
    """

    def test_it_is_exported(self):
        assert "names_a_credential" in secret_filter_module.__all__
        assert not hasattr(secret_filter_module, "_names_a_credential")

    @pytest.mark.parametrize("name", ["HF_TOKEN", "--api-key", "AWS_SECRET_ACCESS_KEY", "PASSWORD"])
    def test_a_credential_name_reads_as_one(self, name):
        assert names_a_credential(name) is True

    @pytest.mark.parametrize("name", ["PRIMUS_AUTHOR", "MONKEY_PATCH_ENABLED", "MAX_TOKENS"])
    def test_the_over_match_is_part_of_the_contract(self, name):
        """Documented and deliberate. Pinned so a tidy-up to word boundaries
        has to argue with this test rather than quietly widen what publishes."""
        assert names_a_credential(name) is True

    def test_the_tokeniser_false_friend_is_exempt(self):
        assert names_a_credential("PRIMUS_TOKENIZER_PATH") is False
        assert names_a_credential("TOKENIZER_SECRET") is True

    def test_it_judges_the_name_only(self):
        """A false answer is not a statement that the value is safe."""
        token = "dapi" + "0123456789abcdef" * 2
        assert names_a_credential("env__PRIMUS_HARMLESS") is False
        assert looks_like_secret("env__PRIMUS_HARMLESS", token) is True


class TestFreeTextAssignmentsAreNotScanned:
    """Scanning free text for NAME=VALUE is deliberately not a feature.

    It needs a list of values that are not secrets to stay off ordinary
    configuration, and that list cannot be completed. Pinned so reintroducing
    it is a decision rather than a drive-by.
    """

    @pytest.mark.parametrize(
        "argv",
        [
            # The reason it was removed: ordinary flags, dropped whole.
            "train pretrain --config flux.yaml --use_auth=false --max_text_tokens=-1",
            "--max_tokens=4096",
            "--key_frames=8",
        ],
    )
    def test_ordinary_configuration_publishes(self, argv):
        assert looks_like_secret("run__argv", argv) is False

    def test_a_short_labelled_secret_publishes_and_that_is_known(self):
        """The accepted cost. A credential typed on a command line is not
        covered; the allow-list that put run__argv in scope is the control."""
        assert looks_like_secret("run__argv", "--api-key" + chr(61) + "hunter2") is False

    @pytest.mark.parametrize(
        "argv",
        [
            "--token" + chr(61) + "dapi" + "0123456789abcdef" * 2,
            "--hf-token" + chr(61) + "hf_" + "A1b2C3d4E5f6G7h8",
            "--uri" + chr(61) + "https://user:dapi" + "0123456789abcdef" * 2 + "@host",
        ],
    )
    def test_a_credential_with_a_known_shape_is_still_caught(self, argv):
        """Removing the assignment rule costs nothing a shape rule covers."""
        assert looks_like_secret("run__argv", argv) is True


class TestAnImageReferenceCanCarryItsDigest:
    """A digest-pinned image is the most precisely identified kind of run.

    `rocm/primus@sha256:<64 hex>` is normal practice for reproducibility, and
    the 64-hex segment clears the entropy floor -- so without the name
    vouching, the runs that pin hardest are the ones that record no image.
    """

    PINNED = "rocm/primus@sha256:" + "74f3095af3b6c6f0268c16e2d939a692" + "499b00c136cd7dd94eb7847a7427cdcf"

    @pytest.mark.parametrize(
        "name",
        ["env__PRIMUS_RUN_IMAGE", "env__SUITE_IMAGE_DIGEST", "env__PRIMUS_IMAGE", "IMAGE"],
    )
    def test_an_image_name_vouches_for_the_digest(self, name):
        assert looks_like_secret(name, self.PINNED) is False

    def test_the_name_still_has_to_say_image(self):
        """The exemption is name-gated like every other digest exemption: the
        same value under a name that claims nothing still drops."""
        assert looks_like_secret("env__PRIMUS_THING", self.PINNED) is True

    def test_a_tagged_reference_was_never_at_risk(self):
        assert looks_like_secret("env__PRIMUS_RUN_IMAGE", "rocm/primus:v26.11") is False

    def test_an_image_name_does_not_vouch_for_a_non_digest(self):
        """IMAGE vouches for hex, not for anything high-entropy that happens to
        sit under an image-ish name."""
        assert looks_like_secret("env__PRIMUS_RUN_IMAGE", "aZ3kQ9mP2xR7vL4nB8tY") is True

    @pytest.mark.parametrize(
        "name",
        ["env__PRIMUS_IMAGE_SESSION", "env__IMAGE_TOKEN_BLOB", "env__SUITE_IMAGE_NONCE"],
    )
    def test_the_name_has_to_END_in_image(self, name):
        """IMAGE is END-anchored, like PINS and REV.

        A field that holds an image reference names it last. Word-anchoring it
        would let any allow-listed name merely STARTING with IMAGE_ vouch for
        hex, so a session token parked under one would publish.
        """
        assert (
            looks_like_secret(name, "bd582ae432692458aef5c1e015db2fea76680058a4996ddd2bcbd3847bdfd0da")
            is True
        )
