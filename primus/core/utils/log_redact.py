###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Redact credentials from a line of free text, keeping the rest of the line.

For log FILES a job is about to upload. Separate from
``secret_filter.looks_like_secret``, which publishes a param whole or not at
all and is tested never to rewrite: affordable for a param, not for a log line,
where a line that vanished is indistinguishable from one never written. The
patterns are secret_filter's; only the decision to rewrite is local. That
module also declines to scan free text for assignments and this does, so
``--api-key=x`` in ``run__argv`` is published as a param and redacted in a log
-- the two layers are strict about different things.

Two passes, each replacing a WHOLE span. **Shape** is ``KNOWN_TOKEN`` anywhere
in the line, mostly per-user credentials, which is the exposure: org
provenance on a shared node is unremarkable, someone's own token is not.
**Name** is ``names_a_credential`` over assignments, which is how a credential
reaches a Primus log at all -- ``log_dict_aligned`` writes every resolved
config key AFTER ``${VAR}`` substitution -- and catches the prefix-less formats
shape cannot.

**Entropy is deliberately unused**, the main design decision: a CamelCase class
name is one unbroken run over ``ENTROPY_MIN_LEN``, so judging log lines that
way rewrote 494 of 12,521 real lines, every hit a false positive. Entropy
separates the populations in a param value, which is one thing; a log line is a
sentence.

**A backstop, not a control.** It misses a credential under a name that does
not advertise itself, a multi-line blob, or one containing a space. The name
pass descends ONE level into a value -- enough for a query string -- so a
credential nested deeper, or named by a word this does not read as one
(``AWSAccessKeyId`` ends in "Id"), still travels. Inherent: a name-based test
cannot find a credential whose name does not say so.

It over-matches too, measured: 18 of 291,296 real log lines, and 2 of the 1,951
keys this repo ships, both of which should redact. That corpus is Primus's own
output, and ``InterceptHandler`` routes every library's records into the same
sinks, so a third-party dump can present a name neither measurement saw.

The runner's ``--env`` echo is NOT a vector: it goes to ``<cwd>/logs/log_*.txt``,
outside ``exp_root``, and is never uploaded.
"""

import re

from primus.core.utils.secret_filter import (
    KNOWN_TOKEN,
    SECRETISH_NAME,
    names_a_credential,
)

__all__ = ["redact_secrets", "REDACTED"]

REDACTED = "<redacted-by-primus>"

# An assignment, in the three forms these logs actually write:
#   NAME=VALUE      the --env echo and CLI key=value overrides
#   NAME   : VALUE  log_dict_aligned's flattened config dump
#   --flag VALUE    the space-separated CLI form, which has no "=" to anchor on
#
# Both separators allow padding on both sides, and that is the whole vector:
# log_dict_aligned left-aligns each key to the longest in the dict, so only a
# key tied for longest gets a single space before the colon -- requiring one
# missed 28,131 of 28,458 config-dump lines. Primus writes the padded-AFTER
# form in dozens of places too (``f"Total parameters:     {n}"``). At least one
# space after the colon is still required, which is what keeps the form off
# ``http://host:8080`` and ``12:30:05``.
#
# Both names are bounded at 128 characters. The quantifier is greedy and
# retried at every offset of an unbroken [\w.\-] run, so a long run forming no
# assignment backtracks QUADRATICALLY; bounded, it is linear. No credential
# name is 128 characters, and the bound was verified byte-identical over the
# measured corpus, where the longest name matched is 48.
#
# The dashed form is matched ONLY with its leading dashes, or the pattern would
# pair any two adjacent words and a sentence containing "key" would lose the
# word after it. Neither value may itself start with "--", or
# ``--api-key --verbose`` redacts the next FLAG.
#
# A value may be an auth SCHEME plus the credential ("Bearer <token>"): matching
# the scheme alone leaves the token beside a marker claiming the line was
# scrubbed. The scheme is captured separately and kept -- it is not secret, and
# says more to someone debugging a 401 than a bare marker.
_ASSIGNMENT = re.compile(
    r"""(?:
          (?P<name>[A-Za-z_][\w.\-]{2,128})
          (?P<sep>\s*=\s*|\s*:\s+)
          (?P<value>(?:(?P<scheme>(?i:Basic|Bearer|Token))[ \t]+)?(?!--)\S+)
        | (?P<flag>--[A-Za-z][\w.\-]{2,128})
          (?P<flagsep>[\s=]+)
          (?P<flagvalue>(?:(?P<flagscheme>(?i:Basic|Bearer|Token))[ \t]+)?(?!--)\S+)
        )
    """,
    re.VERBOSE,
)

# A JWT, matched whole. KNOWN_TOKEN's entry stops at the third dot, which is
# enough for a yes/no verdict but leaves the signature stranded beside the
# marker when only that span is replaced. Runs BEFORE the shape pass.
_JWT = re.compile(r"eyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]+")

# A value no credential takes. This is what makes the name test usable on a log
# line: without it the name test rewrote 78 real lines, all "max_text_tokens=-1".
# A value guard rather than a NAME_FALSE_FRIENDS entry, because exempting
# "*_tokens" would also exempt API_TOKENS.
_NON_SECRET_VALUE = re.compile(
    r"""^(?:
          [+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?   # int, float, scientific
        | 0[xXbBoO][0-9a-fA-F_]+                # hex / binary / octal literal
        | [Tt]rue|[Ff]alse|TRUE|FALSE           # booleans, as YAML and Python write them
        | [Nn]one|NULL|[Nn]ull|~                # the empty values
        | \[\]|\{\}|\(\)                        # empty containers from a config dump
        | =+                                    # a stray separator, not a value: in
                                                # "--api-key = --next" the flag branch
                                                # backtracks onto "=" once the guard
                                                # rejects "--next"
        )$""",
    re.VERBOSE,
)


# A substring test is right where a hit drops a param and wrong where it
# rewrites content in place: of the 1,951 keys Primus ships, 14 lost their
# value that way, 11 of them ordinary config (moe_token_dispatcher_type, five
# *_env_key launcher args, caption_key, key_proj). So the word must be what the
# name ENDS with -- which makes an unqualified MY_THING_KEY a MISS rather than
# a corruption, deliberately.
#
# Splits on separators, camelCase, and the ACRONYM boundary; the last because
# "(?<=[a-z0-9])(?=[A-Z])" needs a lowercase before the capital, so the I->K in
# APIKey (the standard Java spelling) is invisible to it.
_NAME_PARTS = re.compile(r"[._\-]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

# For a run with no boundary at all -- apikey, APIKEY, AUTHTOKEN -- where no
# splitter helps. KEY is in _KEY_SUFFIX instead, so it keeps needing its
# qualifier ("...key" alone fires on monkey); PAT is excluded, since it ends
# ordinary words like compat.
_CREDENTIAL_SUFFIX = re.compile(r"(?:TOKENS?|SECRETS?|PASSWORDS?|PASSWD|CREDENTIALS?|AUTH)$", re.IGNORECASE)
# The same qualifier list as _KEY_QUALIFIER, but fused to the word: "apikey"
# rather than "api_key". monkey does not match, because "mon" is not one.
_KEY_SUFFIX = re.compile(
    r"(?:API|ACCESS|SECRET|PRIVATE|AUTH|CLIENT|APP|LICENSE|SUBSCRIPTION|WANDB|SSH"
    r"|SIGNING|ENCRYPTION|CONSUMER)KEYS?$",
    re.IGNORECASE,
)
_CREDENTIAL_TAIL = re.compile(
    r"^(?:TOKENS?|SECRETS?|PASSWORDS?|PASSWD|CREDENTIALS?|AUTH|AUTHORIZATION|PAT)$",
    re.IGNORECASE,
)
_KEY_TAIL = re.compile(r"^KEYS?$", re.IGNORECASE)
# Qualifiers that make "key" a credential. An admit-list, so a missing entry is
# a miss rather than a destroyed config value -- see the direction note above.
_KEY_QUALIFIER = re.compile(
    r"^(?:API|ACCESS|SECRET|PRIVATE|AUTH|CLIENT|APP|LICENSE|SUBSCRIPTION|WANDB|SSH"
    r"|SIGNING|ENCRYPTION|CONSUMER)$",
    re.IGNORECASE,
)


def _named_by_a_credential(name: str) -> bool:
    """Whether the credential word is what this name ENDS with.

    Three ways to end with one, because a name can be written three ways:
    as components (``hf_access_token``), as camelCase or an acronym run
    (``APIKey``, ``AWSSecretKey``), or with no boundary at all (``apikey``,
    ``AUTHTOKEN``), where the test has to look inside the final part.
    """
    parts = [part for part in _NAME_PARTS.split(name) if part]
    if not parts:
        return False
    if _CREDENTIAL_TAIL.match(parts[-1]):
        return True
    if _KEY_TAIL.match(parts[-1]) and len(parts) >= 2 and _KEY_QUALIFIER.match(parts[-2]):
        return True
    return bool(_CREDENTIAL_SUFFIX.search(parts[-1]) or _KEY_SUFFIX.search(parts[-1]))


# The gate's words, taken from SECRETISH_NAME itself so the two cannot drift.
# ``SECRETISH_NAME.search`` was the gate and profiled as the slowest part of
# this module: a case-insensitive literal alternation is a shape re handles
# poorly, and it ran on every line. Lowering once and testing membership asks
# the same question directly, and equivalence is structural -- a pure
# alternation of literals matches iff one appears, case-folded. If the pattern
# ever stops being one, the words are empty and the pass always runs: slower,
# never less redacted.
_PURE_LITERAL_ALTERNATION = re.compile(r"^\(?[A-Za-z]+(?:\|[A-Za-z]+)*\)?$")
_SECRETISH_WORDS = (
    tuple(w.lower() for w in SECRETISH_NAME.pattern.strip("()").split("|"))
    if _PURE_LITERAL_ALTERNATION.match(SECRETISH_NAME.pattern)
    else ()
)

# Every KNOWN_TOKEN alternative begins with one of these, so a line without any
# of them cannot match and need not be scanned. Spelled out rather than derived,
# because the pattern is not a plain alternation -- and pinned by a test, so a
# new issuer prefix in secret_filter fails loudly here instead of quietly
# ceasing to be redacted.
_KNOWN_TOKEN_MARKS = (
    "dapi",
    "eyj",
    "://",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "github_pat_",
    "hf_",
    "akia",
    "asia",
)


def _redact_known_token(match: "re.Match") -> str:
    """Replace a shape match, keeping the structure that frames it.

    The embedded-URL entry matches ``://user:pass@``, whose delimiters belong to
    the URL -- replacing them too leaves a line that no longer reads as one.
    Every other entry is the credential itself, so it goes whole.
    """
    text = match.group(0)
    if text.startswith("://"):
        return f"://{REDACTED}@"
    return REDACTED


def _by_name(match: "re.Match", inner: bool = False) -> str:
    """Replace one assignment's value, or look one level inside it.

    At module scope deliberately. It closes over nothing, but it refers to
    ITSELF for the inner pass, so as a nested def it becomes a closure and
    redact_secrets builds a cell for it on every line it scrubs.
    """
    name = match.group("name") or match.group("flag") or ""
    named = match.group("name") is not None
    value = match.group("value") if named else match.group("flagvalue")
    separator = match.group("sep") if named else match.group("flagsep")
    # A secretish NAME is not enough on its own -- see _NON_SECRET_VALUE.
    if names_a_credential(name) and _named_by_a_credential(name) and not _NON_SECRET_VALUE.match(value):
        scheme = match.group("scheme") if named else match.group("flagscheme")
        kept = f"{scheme} " if scheme else ""
        return f"{name}{separator}{kept}{REDACTED}"
    # Look INSIDE the value before handing it back. The match spans
    # `name sep value`, and re.sub resumes after it, so a credential nested
    # in the value is never examined -- and the vector this module cites is
    # exactly that shape: `tracking_uri : https://host/api?token=...`, whose
    # outer name is innocuous. One level, which is what a query string is.
    if not inner:
        rewritten = _ASSIGNMENT.sub(lambda m: _by_name(m, inner=True), value)
        if rewritten != value:
            return f"{name}{separator}{rewritten}"
    return match.group(0)


def redact_secrets(text: str) -> str:
    """Replace credential-shaped spans in free text, keeping the rest of it.

    Order matters: name first (so a recognised token under a secretish name is
    replaced once, as a value), then JWT, then the general shape pass.

    A value is ``\\S+``, so a credential containing a space keeps the rest --
    deliberate, because the colon form's values carry a trailing ``(type)``
    annotation that redacting to end-of-line would eat.
    """
    if not text:
        return text

    # One lowering serves both gates. _ASSIGNMENT.sub tries every position of
    # every line, and the shape passes scan every line, so both are skipped on
    # a line that cannot match -- nearly all of them.
    #
    # The name gate is exactly equivalent because the only false friend erased
    # by names_a_credential is TOKENIZ, which CONTAINS "TOKEN", so any name
    # surviving the erasure already matched. A false friend that is not itself
    # secretish would break it; a test pins that.
    low = text.lower()
    if not _SECRETISH_WORDS or any(word in low for word in _SECRETISH_WORDS):
        text = _ASSIGNMENT.sub(_by_name, text)
    # ``low`` is deliberately not recomputed: the name pass can only remove a
    # mark, never add one, since REDACTED carries none. A stale miss would be
    # a wasted scan, not a skipped redaction.
    if any(mark in low for mark in _KNOWN_TOKEN_MARKS):
        text = _JWT.sub(REDACTED, text)
        text = KNOWN_TOKEN.sub(_redact_known_token, text)
    return text
