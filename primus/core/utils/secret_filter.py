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

Three tests, cheapest first, any of which drops the value:

1. **The name** advertises a credential.
2. **A known token shape** appears anywhere in the value -- credentials arrive
   embedded more often than alone, a PAT inside a tracking URI or a JWT
   carrying its own dots.
3. **Segment entropy**, per alphanumeric run of ``ENTROPY_MIN_LEN`` or more.

2 and 3 are independent: 3 catches a format nobody anticipated, 2 catches the
formats whose entropy is ordinary.

**Each test is a SHAPE, which is the design rule.** None of them needs a list
of *values* that are not secrets, and none is added. The one exemption list,
``NAME_FALSE_FRIENDS``, is over NAMES -- enumerable, and ours -- which is why
it can be kept to the cases that have bitten.

Free text is not scanned for ``NAME=VALUE`` pairs. An allow/deny list of values
cannot be completed, so scanning free-form command lines for credentials is
**not a supported feature** -- see what this misses, below.

**What this costs.** Any alphanumeric run of ``ENTROPY_MIN_LEN`` or more
drops the whole value, and ordinary identifiers reach it --
``FluxTransformer2DModel`` is 22 characters at 3.97 bits/char. The cost falls
mostly on ``run__argv``: a recipe naming its model by repo id publishes its
command line intact, one pointed at an HF cache path does not. No shipped
recipe passes a class name on a command line.

**What this misses is a line, not a list.** Entropy cannot see a short value:
the maximum for length n is log2(n), so nothing under 12 characters reaches the
floor and test 3 does not look below 20. A credential is missed when every
alphanumeric run is shorter than that AND no known shape matches AND the name
does not advertise it. So these pass: a UUID-format secret (longest run 12; the
same value unhyphenated is caught), a basic-auth pair ``user:p4ssw0rd-h3re``,
an Azure-style connection string whose key is a 12-character field, and
``--api-key=hunter2`` inside ``run__argv``.

No pattern is added for bare UUIDs: one is as often a device or run id as a
secret, and a ``KNOWN_TOKEN`` entry drops the WHOLE value. The same reasoning
bars a general "short mixed run" rule.

The allow-list, not this, is the control: these misses only bite for a
credential sitting in an allow-listed ``PRIMUS_*`` or ``SUITE_*`` name.
"""

import math
import re

__all__ = [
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
]

# A name that advertises itself. Cheap, and the common case.
#
# Matches as a SUBSTRING, deliberately: APIKEY and ACCESSTOKEN carry no
# separator, and a word-boundary version would pass them. The cost is
# over-matching -- AUTHOR contains AUTH, MONKEY contains KEY -- which drops a
# provenance field. That is the right direction for a backstop: a missing param
# is visible wherever it was going, a published credential is not.
SECRETISH_NAME = re.compile(r"(TOKEN|SECRET|KEY|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.IGNORECASE)

# Words that merely CONTAIN one of the above and never name a credential,
# erased before the match so PRIMUS_TOKENIZER_PATH is judged on the rest.
#
# The stem, not one word: TOKENIZED_DATA_PATH names the training corpus in 83
# recipes, primary provenance to lose over a substring. Every entry is a hole,
# so this stays at cases that have bitten -- and the erasure is narrow:
# TOKENIZER_SECRET loses only the stem, leaving ER_SECRET, still a match.
NAME_FALSE_FRIENDS = re.compile(r"TOKENIZ", re.IGNORECASE)

# Credential formats with a recognisable prefix, matched ANYWHERE in the value:
# these arrive embedded far more often than alone.
#
# Every prefixed form carries the issuer's documented length, so it cannot fire
# on ordinary text -- a bare "hf_" would match /data/hf_home. The one entry that
# is not a prefix is the embedded-credential URL, matched on structure instead,
# which needs no length bound because that shape does not occur by accident.
#
# A deny-list: it fails open on every format not listed, which is why segment
# entropy below is what catches the shapes nobody enumerated.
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

# Entropy is judged per segment, because whole-value scores do not separate the
# two populations: the config stem flux_1_schnell_sq256_synthetic-FP8 scores
# 4.28 bits/char against a real Databricks PAT's 4.13 -- the provenance scores
# HIGHER than the credential, so no threshold separates them. Shape does: an
# identifier is words joined by _ or -, a credential is one unbroken run. So
# "_" and "-" are separators here, not token characters, which leaves "flux",
# "schnell", "synthetic" under the floor and skipped while a token stays whole.
#
# A segment is defined by what it CONTAINS, so any character that is not
# [A-Za-z0-9] ends one, including the quotes a shell puts around a token. A
# list of terminators would have to enumerate quotes, ";", "[]", "|", "%" and
# "~" to say the same, and omitting one leaves a token glued to its
# punctuation and never examined.
#
# The residue: a url-safe base64 secret whose "-"/"_" break every run below the
# floor passes. KNOWN_TOKEN covers the issuers that mint those.
_SEGMENT_CHARS = "A-Za-z0-9"
_SEGMENT = re.compile(r"[%s]+" % _SEGMENT_CHARS)

# Below this length there is not enough signal to judge, and entropy could not
# reach the floor anyway: the maximum for a string of length n is log2(n), so
# nothing under 12 characters can score 3.5. Segments are already alphanumeric
# runs by construction, so this length is the whole admission rule.
ENTROPY_MIN_LEN = 20

# Digests are provenance worth keeping and score above the floor (SHA-1 ~3.7,
# SHA-256 ~4.0), so without an exemption every commit hash drops. Hex-shaped
# ALONE cannot be that exemption -- a session token or HMAC is lowercase hex
# just as often -- so the NAME has to agree the field holds a digest, and the
# ambiguous case drops.
#
# Bounds and case follow DIGEST_NAME, which vouches for SHA384 and SHA512 (96
# and 128 hex characters), and for uppercase because only git guarantees
# lowercase. Both only widen an exemption the name has already granted.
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
# ANCHORING, per entry rather than one rule for all, because both failure
# directions are live. Too loose publishes a token: unanchored, PINS? fires on
# MAPPING and SHIPPING, SHA on SHARED/SHARD/SHAPE, VARIANT on INVARIANT -- and
# PRIMUS_/SUITE_ are allow-listed, so each would let a hex session token under
# an ordinary name vouch for itself. Too narrow drops provenance: SHA anchored
# to SHA(1|224|256|384|512)? loses SHA256SUM, SHA3_256 and FILE_HASHES, the
# names a benchmark record uses. Hence the enumerated suffixes.
#
# PINS, REV and IMAGE are END-anchored: a word anchor would match PIN_MEMORY
# (a dataloader setting), REV_COUNT (a counter) and IMAGE_SESSION (a token
# under a name that merely starts with it), while a field that really holds
# one names it last (SUBMODULE_PINS, IMAGE_REV, PRIMUS_RUN_IMAGE). The leading
# (^|_) lets a bare "pins", "rev" or "image" vouch like a bare "variant" does.
# SUITE_IMAGE_DIGEST is covered by DIGEST, not by IMAGE.
#
# The SHA digit alternatives are longest-first on purpose: with 1|2|3 ahead of
# 224|256|512 the engine takes the single digit, fails the lookahead and
# recovers only by backtracking.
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
        | (^|_)(REV|PINS?|IMAGE)$                 # END-anchored: not PIN_MEMORY, not IMAGE_SESSION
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


def names_a_credential(name: str) -> bool:
    """Whether a NAME advertises a credential -- ``HF_TOKEN``, ``--api-key``.

    The name half of the verdict, public so a publisher needing only that does
    not re-derive ``SECRETISH_NAME`` over ``NAME_FALSE_FRIENDS``.

    Judges the NAME only: a false answer is not a statement that the value is
    safe. ``looks_like_secret`` is the verdict for a pair.

    Over-matches on purpose -- ``AUTHOR`` and ``MONKEY`` both answer true --
    which is why it is asked of names, bounded and ours, rather than of text
    found inside a value.
    """
    return bool(SECRETISH_NAME.search(NAME_FALSE_FRIENDS.sub("", name)))


def looks_like_secret(name: str, value: str) -> bool:
    """Whether to drop an otherwise-allowed variable.

    Three independent reasons, any one of which drops the WHOLE value: the name
    reads like a credential, a known token shape appears anywhere in it, or some
    segment is an opaque high-entropy run that is not a digest. The module
    docstring has the why.

    The digest exemption needs the NAME to agree, not just the segment -- hex
    describes a session token as well as a commit hash -- and is applied per
    segment, so a SHA inside a longer value is exempt on the same terms as a
    bare one.

    Both arguments must be ``str``; coerce before calling, so a bad value drops
    rather than raising on the publish path.
    """
    if names_a_credential(name):
        return True
    if KNOWN_TOKEN.search(value):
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
