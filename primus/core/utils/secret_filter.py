###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Decide whether a name/value pair looks like a credential.

A publish-time control, and a different layer from the repository's gitleaks
configuration: gitleaks scans source at commit time, this screens values a
running job is about to send somewhere -- an MLflow tracking server, a results
database, a report.

Shared so the next publisher does not reimplement it, and so an auditor asking
"what stops a token reaching an external service" finds one answer. Standard
library only, no Primus imports: anything that publishes should be able to use
it without dragging a backend in.

**This is a BACKSTOP, not the control.** The control is the allow-list the
caller applies to names before anything gets here; this catches the residual
case of an allowed name carrying a credential-shaped value.

**The verdict is all-or-nothing: a value is published exactly as given, or not
at all.** It is never rewritten. A credential split on ``-`` or ``_`` is
several segments of one secret, so rewriting the offending segment alone
publishes the rest, and rewriting its neighbours costs the benign content the
rewrite existed to keep. A per-value verdict is the part an auditor can
confirm by reading it.

Four tests, cheapest first, any of which drops the value:

1. **The name** advertises a credential.
2. **A known token shape** appears anywhere in the value. Credentials usually
   arrive embedded rather than alone: a Databricks PAT inside a tracking URI,
   a JWT carrying its own dots.
3. **An embedded flag names a credential** -- ``--api-key=x``, ``PASSWORD=y``.
   Test 1 sees only the param's name, which for a command line is
   ``run__argv`` and says nothing.
4. **Segment entropy.** The value is cut into runs of alphanumerics and each
   run of ``ENTROPY_MIN_LEN`` or more is judged on its own. Splitting is what
   makes entropy usable: whole-value scores do not separate the populations,
   since a configuration path scores 3.90 bits/char and a config stem 4.28
   against a real Databricks token's 4.13.

Tests 2 and 4 are independent: 4 is shape-agnostic, so a format nobody
anticipated is caught by its randomness, and 2 covers the formats whose
entropy is ordinary.

**What this costs.** Any unbroken alphanumeric run of ``ENTROPY_MIN_LEN`` or
more drops the whole value, and ordinary identifiers reach that length --
``FluxTransformer2DModel`` is 22 characters at 3.97 bits/char. The cost falls
mostly on ``run__argv``: a recipe naming its model by Hugging Face repo id
publishes its command line intact, one pointed at an HF cache path does not.
No shipped recipe passes a class name on the command line, and the 126
gate-screened params of a live run are published whole.

**What this misses.** Entropy cannot see a short value: the maximum for a
string of length n is log2(n), so nothing under 12 characters can reach the
floor, and test 4 does not look below 20. A credential whose every
alphanumeric run is shorter than that is caught only if test 2 knows its shape
or test 3 sees it labelled. These pass:

* a UUID-format secret -- ``8f14e45f-ceea-167a-5a36-dedd4bea2543``, longest
  run 12. The same value without the hyphens is caught.
* a basic-auth pair -- ``user:p4ssw0rd-h3re``
* any short secret assigned to a name that does not advertise itself

No pattern is added for bare UUIDs: a bare UUID is as often a device, job or
run identifier as a secret, and a ``KNOWN_TOKEN`` entry drops the WHOLE value,
so it would discard ordinary provenance under any allow-listed name carrying
one. The same reasoning bars a general "short mixed run" rule.

The allow-list, not this, is the control: these misses only bite for a
credential sitting in an allow-listed ``PRIMUS_*`` or ``SUITE_*`` name.
"""

import math
import re

__all__ = [
    "looks_like_secret",
    "shannon_entropy",
    "SECRETISH_NAME",
    "NAME_FALSE_FRIENDS",
    "KNOWN_TOKEN",
    "DIGEST",
    "DIGEST_NAME",
    "ENTROPY_MIN_LEN",
    "ENTROPY_MIN_BITS",
]

# A name that advertises itself. Cheap, and the common case.
#
# Matches as a SUBSTRING, deliberately: APIKEY and ACCESSTOKEN carry no
# separator, and a word-boundary version would pass them. The cost is
# over-matching -- AUTHOR contains AUTH, MONKEY contains KEY -- which drops a
# provenance field. That is the right direction for a backstop: a missing param
# is visible wherever it was going, a published credential is not.
SECRETISH_NAME = re.compile(r"(TOKEN|SECRET|KEY|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.IGNORECASE)

# Words that merely CONTAIN one of the above and never name a credential. Erased
# from the name before it is matched, so PRIMUS_TOKENIZER_PATH is judged on the
# rest of its name rather than on "TOKEN".
#
# The stem, not one word: TOKENIZER_PATH, TOKENIZED_DATA_PATH and
# TOKENIZATION_MODE are all tokeniser vocabulary, and the middle one names the
# training corpus in 83 recipes -- primary provenance to lose over a substring.
#
# Kept to cases that have actually bitten, because every entry is a hole. The
# erasure is narrow enough to stay safe: TOKENIZER_SECRET loses only the stem,
# leaving ER_SECRET, which SECRETISH_NAME still matches.
NAME_FALSE_FRIENDS = re.compile(r"TOKENIZ", re.IGNORECASE)

# Credential formats with a recognisable prefix, matched ANYWHERE in the value
# rather than against the whole of it: these arrive embedded far more often than
# alone -- a Databricks PAT inside a tracking URI, a JWT inside a header blob.
#
# Every prefixed form carries a length requirement so it cannot fire on ordinary
# text: a bare "hf_" would match the path /data/hf_home, and "AKIA" without its
# 16 trailing characters is just a word. Lengths are the issuers' documented
# ones. The one entry that is not a prefix is the embedded-credential URL, which
# is matched on structure instead -- "://user:something@" -- and needs no length
# bound because that shape does not occur by accident.
#
# A deny-list, and it fails open on every format not listed -- which is why it
# is step 2 of four and not the whole filter. Segment entropy below is what
# catches the shapes nobody enumerated.
KNOWN_TOKEN = re.compile(
    r"""(
          dapi[0-9a-f]{32}              # Databricks personal access token
        | eyJ[\w-]{8,}\.[\w-]{8,}\.     # JWT: header.payload.signature
        | ://[^/@\s:]*:[^/@\s]+@        # credentials embedded in a URL
        | gh[pous]_[A-Za-z0-9]{20,}     # GitHub personal/oauth/user/server token
        | github_pat_[A-Za-z0-9_]{20,}  # GitHub fine-grained token
        | hf_[A-Za-z0-9]{16,}           # Hugging Face token
        | (AKIA|ASIA)[0-9A-Z]{16}       # AWS access key id / STS session key
    )""",
    re.VERBOSE,
)

# Flags that name a credential and carry it in the same breath -- --api-key=x,
# PASSWORD=y. The tests above see only the PARAM's name, which for a command
# line is "run__argv" and says nothing, and entropy cannot reach a short value.
#
# The name half reuses SECRETISH_NAME and NAME_FALSE_FRIENDS, so whatever makes
# a param name credential-ish makes an embedded flag name credential-ish, and
# TOKENIZER_PATH is exempt in both places.
#
# A purely numeric assignment is never a credential, which is what keeps this
# off max_tokens=4096 and key_frames=8. Anything else assigned to a
# credential-shaped name drops the value, so --max_tokens=unlimited costs the
# whole command line -- the same direction every rule here leans, because a
# missing param is visible wherever it was going and a published credential is
# not.
_ASSIGNMENT = re.compile(r"([A-Za-z0-9_.\-]+)\s*=\s*([^\s]+)")

# Entropy is judged per segment, not over the whole value. Measured, whole-value
# scores do not separate the two populations: /opt/rocm/lib/libamdhip64.so is
# 3.90 bits/char against a real Databricks PAT's 4.13, and the config stem below
# beats the token outright. A threshold placed anywhere in that range either
# passes credentials or drops provenance. Splitting on the characters that carry
# the structure leaves each piece judgeable on its own.
#
# "_" and "-" are separators, not token characters, and that is load-bearing.
# The config stem flux_1_schnell_sq256_synthetic-FP8 scores 4.28 bits/char
# against a real Databricks PAT's 4.13 -- the provenance scores HIGHER than the
# credential, so no threshold separates them while both are single segments.
# Shape does: an identifier is words joined by _ or -, a credential is one
# unbroken run. Splitting leaves "flux", "schnell", "synthetic" under the floor
# and skipped, while a token stays whole.
#
# A segment is defined by what it CONTAINS -- a run of alphanumerics -- so any
# character that is not [A-Za-z0-9] ends one, including the quotes a shell puts
# around a token. A list of terminators would have to enumerate quotes, ";",
# "[]", "|", "%" and "~" to say the same thing, and omitting one leaves a token
# glued to its punctuation and never examined.
#
# The residue: a url-safe base64 secret whose "-"/"_" break every run below the
# floor passes. KNOWN_TOKEN covers the issuers that mint those, and the
# allow-list covers the rest.
_SEGMENT_CHARS = "A-Za-z0-9"
_SEGMENT = re.compile(r"[%s]+" % _SEGMENT_CHARS)

# Below this length there is not enough signal to judge, and entropy could not
# reach the floor anyway: the maximum for a string of length n is log2(n), so
# nothing under 12 characters can score 3.5. Segments are already alphanumeric
# runs by construction, so this length is the whole admission rule.
ENTROPY_MIN_LEN = 20

# Digests are provenance worth keeping and score above the floor (a SHA-1 is
# ~3.7, a SHA-256 ~4.0), so without an exemption every commit hash is dropped.
# But hex-shaped ALONE cannot be that exemption: a session token or HMAC is
# lowercase hex just as often, and a 32-char one scores ~3.8, so a value-only
# rule publishes exactly those. The NAME has to agree the field holds a digest.
# Losing a commit SHA from published params is a small and visible loss;
# publishing a token is neither, so the ambiguous case drops.
# Bounds and case follow DIGEST_NAME, which vouches for SHA384 and SHA512 --
# 96 and 128 hex characters. Case-insensitive because git writes lowercase
# while sha256sum output from elsewhere and several Windows tools are
# uppercase. Both only ever widen an exemption the name has already granted.
DIGEST = re.compile(r"^[0-9a-fA-F]{7,128}$")
# Entries that are not the word "digest" but name fields which legitimately
# hold one: PINS (a submodule pin IS a commit -- SUITE_SUBMODULE_PINS carries
# bare 40-char SHAs, and without it a benchmark run records the Primus commit
# while dropping the field saying which Turbo and Megatron were in the build)
# and VARIANT (a Hugging Face cache path ends .../snapshots/<40-char sha>, so
# without it every run loading from the cache drops the field saying which
# checkpoint it used; a credential-bearing mirror URL is still caught by
# KNOWN_TOKEN's "://user:pass@").
#
# ANCHORING. Each entry carries the anchor it needs rather than one rule
# applied to all, because the two failure directions are both live:
#
#   Too loose publishes a token. Unanchored, PINS? fires on MAPPING and
#   SHIPPING, SHA on SHARED/SHARD/SHAPE, VARIANT on INVARIANT and COVARIANT.
#   PRIMUS_ and SUITE_ are allow-listed prefixes, so each of those let a hex
#   session token under an ordinary name vouch for itself.
#
#   Too narrow drops provenance. Anchoring SHA to SHA(1|224|256|384|512)?
#   lost SHA256SUM, SHA3_256 and FILE_HASHES -- exactly the names a benchmark
#   record uses. Hence the enumerated suffixes, plurals included.
#
#   PINS and REV are END-anchored, not word-anchored. A word anchor matches
#   them anywhere in the name, and PIN_MEMORY is a PyTorch dataloader setting
#   while REV_COUNT is an ordinary counter -- (^|_)PINS?(?=$|_) made both
#   vouch for hex. A field that really holds a pin or a revision names it
#   last (SUBMODULE_PINS, IMAGE_REV), so the end anchor costs nothing. The
#   leading (^|_) is there so a bare "pins" or "rev" vouches like a bare
#   "variant" does; without it the two branches disagreed about bare names.
#
#   The SHA digit alternatives are ordered longest-first. Left to right with
#   1|2|3 ahead of 224|256|512, the engine matches the single digit, fails the
#   lookahead on the remainder and relies on backtracking to recover -- which
#   it does here, but only by accident of this particular pattern.
DIGEST_NAME = re.compile(
    r"""(
        (^|_)(
              COMMIT                              # COMMIT_SHA, primus_commit
            | DIGEST                              # IMAGE_DIGEST
            | SHA(224|256|384|512|1|2|3)?(SUMS?)? # SHA, GIT_SHA, SHA256SUM(S), SHA2_256
            | HASH(ED|ES)?                        # HASH, FILE_HASHES, HASHED_NAME
            | REVISION
            | BUILD_ID
            | VARIANT
        )(?=$|_)
        | (^|_)(REV|PINS?)$                       # END-anchored: not PIN_MEMORY, not REV_COUNT
    )""",
    re.IGNORECASE | re.VERBOSE,
)

# A FLOOR, not a ceiling: a value at or above this is treated as a secret, so
# raising this number LOOSENS the filter.
ENTROPY_MIN_BITS = 3.5


def shannon_entropy(value: str) -> float:
    """Bits per character. Only meaningful for dense, unstructured values."""
    if not value:
        return 0.0
    counts: dict = {}
    for char in value:
        counts[char] = counts.get(char, 0) + 1
    length = len(value)
    return -sum((n / length) * math.log2(n / length) for n in counts.values())


def _names_a_credential(name: str) -> bool:
    """Whether a name advertises a credential, false friends already removed.

    One place, because it is asked twice: of the param's own name, and of each
    flag name embedded in a value.
    """
    return bool(SECRETISH_NAME.search(NAME_FALSE_FRIENDS.sub("", name)))


def _assigns_a_credential(value: str) -> bool:
    """Whether the value contains a ``name=secret`` assignment.

    A numeric assignment is never a credential; anything else under a
    credential-shaped name is treated as one. See ``_ASSIGNMENT``.
    """
    return any(
        _names_a_credential(assigned_name) and not assigned.isdigit()
        for assigned_name, assigned in _ASSIGNMENT.findall(value)
    )


def looks_like_secret(name: str, value: str) -> bool:
    """Whether to drop an otherwise-allowed variable.

    Four independent reasons, any one of which drops the WHOLE value: the name
    reads like a credential, a known token shape appears anywhere in the value,
    the value assigns something to a credential-shaped flag name, or some
    segment of the value is an opaque high-entropy run that is not a digest.
    See the module docstring for why the value is split before judging, and for
    why the verdict is all-or-nothing.

    The digest exemption needs the NAME to agree, not just the segment: hex
    alone describes a session token as well as it describes a commit hash. It is
    applied per segment so that a commit SHA inside a longer value -- a tag, a
    path with a build id -- is exempt on the same terms as a bare one.

    Both arguments must be ``str``. Callers coercing from another type should do
    so before calling, so a bad value is dropped rather than raising on the
    publish path.
    """
    if _names_a_credential(name):
        return True
    if KNOWN_TOKEN.search(value):
        return True
    if _assigns_a_credential(value):
        return True

    name_vouches_for_digests = bool(DIGEST_NAME.search(name))
    for segment in _SEGMENT.findall(value):
        # Segments shorter than ENTROPY_MIN_LEN carry no usable signal, which
        # is what keeps hostnames, flags and version numbers out of the check.
        if len(segment) < ENTROPY_MIN_LEN:
            continue
        if name_vouches_for_digests and DIGEST.match(segment):
            continue
        if shannon_entropy(segment) >= ENTROPY_MIN_BITS:
            return True
    return False
