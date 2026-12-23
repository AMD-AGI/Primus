###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Decide whether a name/value pair looks like a credential.

A publish-time control, and a different layer from the repository's gitleaks
configuration: gitleaks scans source at commit time, this screens values a
running job is about to send somewhere -- an MLflow tracking server, a results
database, a report. The two share intent and nothing else.

Shared rather than kept beside its first caller so that the next publisher does
not reimplement it, and so an auditor asking "what stops a token reaching an
external service" finds one answer. Standard library only, no Primus imports:
anything that publishes should be able to use it without dragging a backend in.

**This is a BACKSTOP, not the control.** The control is the allow-list the
caller applies to names before anything gets here; this catches the residual
case of an allowed name carrying a credential-shaped value.

**The verdict is all-or-nothing: a value is published exactly as given, or not
at all.** It is never rewritten.

Rewriting only the offending segment is the obvious alternative, and it does
not hold. A credential split on ``-`` or ``_`` is several segments of ONE
secret and only the longest trips the floor, so replacing that one publishes
the rest; replacing its neighbours too costs the benign content the rewrite
existed to keep, and any rule for which neighbours is defeated by a shape it
did not anticipate. A per-value verdict is the part an auditor can confirm by
reading it.

The cost is a value dropped whole for one opaque component. It falls mostly on
``run__argv``, and not on every run: a recipe naming its model by Hugging Face
repo id publishes its command line intact; one pointed at an HF cache path or
a hash-named directory does not.

Three tests, cheapest first, any of which drops the value:

1. **The name** advertises a credential.
2. **A known token shape** appears anywhere in the value. Credentials are
   usually embedded, not alone: a Databricks PAT arrives inside a tracking URI,
   a JWT carries its own dots. A value-wide shape match sees those.
3. **Segment entropy.** The value is cut into runs of alphanumerics -- every
   other character ends one, including the ``_`` and ``-`` inside an
   identifier and the quotes a shell puts around a token -- and each run is
   judged on its own. Splitting first is what makes entropy usable at all:
   measured, a configuration path scores 3.90 bits/char and a config stem
   4.28, against a real Databricks token's 4.13. The populations overlap, so
   judging the value as one string either passes credentials or drops
   provenance, whatever the threshold.

   Defined as the RUN rather than as a list of terminators, deliberately: an
   enumerated list omits something -- quotes, ``;``, ``[]``, ``|``, ``%``,
   ``~`` are the ones that matter, since a shell-quoted token stays glued to
   its punctuation and is then never examined. The complement cannot be
   under-specified that way. See ``_SEGMENT``.

Step 3 is shape-agnostic, so a credential format nobody anticipated is still
caught by its randomness; step 2 covers the formats whose entropy is ordinary.
Neither subsumes the other.

**What this misses, specifically.** Step 3 only ever examines an unbroken
alphanumeric run of ``ENTROPY_MIN_LEN`` characters or more, so a credential
whose every run is shorter is never looked at. These pass, measured:

* a UUID-format secret -- ``8f14e45f-ceea-167a-5a36-dedd4bea2543``, longest
  run 12. The same value with the hyphens removed is caught.
* an Azure-style connection string, whose secret sits in a 12-character
  ``...Key=`` field between semicolons -- not written out here, because a
  scanner matches it on shape and would block the commit
* a basic-auth pair -- ``user:p4ssw0rd-h3re``

No pattern is added for bare UUIDs, though one would close most of the first
case: a bare UUID is as often a device, job or run identifier as a secret, and
a KNOWN_TOKEN entry drops the WHOLE value, so it would silently discard
ordinary provenance under any allow-listed name that carries one. The same
reasoning bars a general "short mixed run" rule.

A low-entropy secret of an unrecognised shape -- a short passphrase, a
predictable key -- passes for the same reason. Nothing about such a value
distinguishes it from provenance, which is why the allow-list, not this, is
the control: these only bite for a credential sitting in an allow-listed
``PRIMUS_*`` or ``SUITE_*`` name.
"""

import math
import re

__all__ = [
    "looks_like_secret",
    "shannon_entropy",
    "SECRETISH_NAME",
    "NAME_FALSE_FRIENDS",
    "KNOWN_TOKEN",
    "OPAQUE_TOKEN",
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
# is step 2 of three and not the whole filter. Segment entropy below is what
# catches the shapes nobody enumerated.
KNOWN_TOKEN = re.compile(
    r"""(
          dapi[0-9a-f]{32}              # Databricks personal access token
        | eyJ[\w-]{8,}\.[\w-]{8,}\.     # JWT: header.payload.signature
        | ://[^/@\s:]+:[^/@\s]+@        # credentials embedded in a URL
        | ghp_[A-Za-z0-9]{20,}          # GitHub personal access token
        | github_pat_[A-Za-z0-9_]{20,}  # GitHub fine-grained token
        | hf_[A-Za-z0-9]{16,}           # Hugging Face token
        | AKIA[0-9A-Z]{16}              # AWS access key id
    )""",
    re.VERBOSE,
)

# Entropy is judged per segment, not over the whole value. Measured, whole-value
# scores do not separate the two populations: /opt/rocm/lib/libamdhip64.so is
# 3.90 bits/char against a real Databricks PAT's 4.13, and the config stem below
# beats the token outright. A threshold placed anywhere in that range either
# passes credentials or drops provenance. Splitting on the characters that carry
# the structure leaves each piece judgeable on its own.
#
# "_" and "-" are separators here, not token characters, and that is load-
# bearing rather than tidy. Measured: the config stem
# flux_1_schnell_sq256_synthetic-FP8 scores 4.28 bits/char against a real
# Databricks PAT's 4.13 -- the provenance scores HIGHER than the credential, so
# no threshold can separate them while both are single segments. What does
# separate them is shape: an identifier is words joined by _ or -, a credential
# is one unbroken run. Splitting on them leaves "flux", "schnell", "synthetic"
# (all under the length floor, all skipped) while a token stays whole.
#
# The residue: a url-safe base64 secret whose "-"/"_" happen to break every run
# below the floor passes the entropy test. KNOWN_TOKEN covers the issuers that
# mint those, and the allow-list covers the rest. Accepting that beats the
# alternative, which silently drops real provenance on every run.
#
# A segment is a run of alphanumerics, and EVERYTHING else is a separator.
#
# Defined by what a segment contains rather than by a list of the characters
# that end one, because the list was the bug. It named /:.@?&=_-+, and
# whitespace, which omits quotes, ";", "[]", "|", "%" and "~" -- so a token
# stayed glued to the punctuation around it, the glued run failed the
# alphanumeric shape test below, and entropy was never consulted at all.
# Measured: --token=TOKEN published verbatim with the quotes on, and dropped
# without them. Shell quoting is the ordinary way a credential reaches a
# command line, so that was the common case, not the corner.
#
# The complement cannot be under-specified the way the list was: any character
# that is not [A-Za-z0-9] ends a segment, whatever it is.
_SEGMENT_CHARS = "A-Za-z0-9"
_SEGMENT = re.compile(r"[%s]+" % _SEGMENT_CHARS)

# Below this length there is not enough signal to judge. The token pattern
# below is BUILT from this, not given the same number again: with the length
# spelled twice the regex silently wins and this stops being a control.
ENTROPY_MIN_LEN = 20

# What a segment must look like before entropy is consulted: one unbroken run of
# alphanumerics, at least ENTROPY_MIN_LEN of them. Built from the same character
# class as _SEGMENT, so the two state one rule: a segment IS the run, and this
# is how long it has to be. Previously they were independent, and a segment the
# splitter produced could fail this shape test and be skipped silently.
OPAQUE_TOKEN = re.compile(r"^[%s]{%d,}$" % (_SEGMENT_CHARS, ENTROPY_MIN_LEN))

# Digests are provenance worth keeping and score above the floor (a SHA-1 is
# ~3.7, a SHA-256 ~4.0), so without an exemption every commit hash is dropped.
# But hex-shaped ALONE cannot be that exemption: a session token or HMAC is
# lowercase hex just as often, and a 32-char one scores ~3.8, so a value-only
# rule publishes exactly those. The NAME has to agree the field holds a digest.
# Losing a commit SHA from published params is a small and visible loss;
# publishing a token is neither, so the ambiguous case drops.
DIGEST = re.compile(r"^[0-9a-f]{7,64}$")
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


def looks_like_secret(name: str, value: str) -> bool:
    """Whether to drop an otherwise-allowed variable.

    Three independent reasons, any one of which drops the WHOLE value: the name
    reads like a credential, a known token shape appears anywhere in the value,
    or some segment of the value is an opaque high-entropy run that is not a
    digest. See the module docstring for why the value is split before judging,
    and for why the verdict is all-or-nothing.

    The digest exemption needs the NAME to agree, not just the segment: hex
    alone describes a session token as well as it describes a commit hash. It is
    applied per segment so that a commit SHA inside a longer value -- a tag, a
    path with a build id -- is exempt on the same terms as a bare one.

    Both arguments must be ``str``. Callers coercing from another type should do
    so before calling, so a bad value is dropped rather than raising on the
    publish path.
    """
    if SECRETISH_NAME.search(NAME_FALSE_FRIENDS.sub("", name)):
        return True
    if KNOWN_TOKEN.search(value):
        return True

    name_vouches_for_digests = bool(DIGEST_NAME.search(name))
    for segment in _SEGMENT.findall(value):
        # Short or structured pieces carry no usable signal; skipping them is
        # what keeps hostnames, flags and version numbers out of the check.
        if len(segment) < ENTROPY_MIN_LEN or not OPAQUE_TOKEN.match(segment):
            continue
        if name_vouches_for_digests and DIGEST.match(segment):
            continue
        if shannon_entropy(segment) >= ENTROPY_MIN_BITS:
            return True
    return False
