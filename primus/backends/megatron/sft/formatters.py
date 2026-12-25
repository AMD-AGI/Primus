###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Megatron-local SFT conversation formatters and strategy selection."""

from dataclasses import replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from primus.backends.megatron.sft.schema import (
    FormattedSFTSample,
    SFTMessage,
    SFTSample,
    TextSegment,
    collapse_messages_to_single_turn,
)


def _normalize_messages(messages: Sequence[object]) -> Tuple[SFTMessage, ...]:
    """Normalize untyped message payloads to SFTMessage objects."""
    normalized = []
    for message in messages:
        if isinstance(message, SFTMessage):
            normalized.append(message)
        elif isinstance(message, Mapping):
            normalized.append(SFTMessage.from_mapping(message))
    return tuple(normalized)


class ConversationFormatter:
    """Base formatter that maps normalized SFT samples to formatted text."""

    supports_messages = False

    def normalize(self, record: Mapping[str, Any]) -> SFTSample:
        """Map a raw dataset record to an :class:`SFTSample`.

        Formatters for datasets with their own field names override this, so
        those aliases apply only when that formatter is selected.
        """
        return SFTSample.from_mapping(record)

    def format_sample(self, sample: SFTSample) -> FormattedSFTSample:
        """Format a normalized sample into supervision-aware segments."""
        raise NotImplementedError

    def format_conversation(
        self,
        instruction: str,
        response: str,
        input_text: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> tuple[str, int]:
        """Backward-compatible helper used by existing dataset tests/callers."""
        formatted = self.format_sample(
            SFTSample(
                instruction=instruction,
                response=response,
                input_text=input_text,
                system_prompt=system_prompt,
            )
        )
        return formatted.text, formatted.first_supervised_offset

    def get_special_tokens(self) -> Dict[str, str]:
        """Return special tokens used in this format."""
        return {}


class SquadFormatter(ConversationFormatter):
    """SQuAD-style single-line prompt/response format.

    This formatter is byte-identical to what Megatron-Bridge's
    ``process_squad_example`` (combined with the default
    ``prompt_template="{input} {output}"`` of ``GPTSFTDataset``) emits, so
    Native SFT can be A/B-benchmarked against Bridge under the *same*
    training text on the SQuAD dataset.

    Bridge-side reference:
      * ``megatron/bridge/data/hf_processors/squad.py``::
            _input  = f"Context: {context} Question: {question} Answer:"
            _output = answers["text"][0]
      * ``megatron/bridge/data/datasets/sft.py``::
            prompt_template = "{input} {output}"

    Final text (with all three fields ``.strip(" ")``-ed, matching Bridge):
        ``Context: <ctx> Question: <q> Answer: <ans>``

    Notes:
      * The single space between ``Answer:`` and the answer is held at the
        START of the supervised segment, not at the END of the prompt
        segment. This mirrors Bridge's
        ``prompt_template = "{input} {output}"`` where ``_input`` ends with
        ``Answer:`` (no trailing space) and the space is part of the join
        between input and output. With this layout, after per-segment
        tokenize the leading space token of the answer becomes the first
        token of segment 1 (rather than the last token of segment 0), which
        is what makes Native's supervised range start exactly at the same
        token Bridge supervises (the colon-prefixed answer span).
      * ``system_prompt`` and the ``messages`` multi-turn channel are not
        supported -- SQuAD is single-turn QA. If a sample carries either,
        we fall back to using the collapsed instruction/response pair.
    """

    def format_sample(self, sample: SFTSample) -> FormattedSFTSample:
        sample = collapse_messages_to_single_turn(sample)
        ctx = (sample.input_text or "").strip(" ")
        q = (sample.instruction or "").strip(" ")
        ans = (sample.response or "").strip(" ")
        return FormattedSFTSample(
            segments=(
                TextSegment(text=f"Context: {ctx} Question: {q} Answer:"),
                TextSegment(text=f" {ans}", supervise=True),
            )
        )


class XSumFormatter(ConversationFormatter):
    """XSum extreme-summarization format (``EdinburghNLP/xsum``).

    XSum records carry ``document`` (a BBC article) and ``summary`` (a single
    sentence). :meth:`normalize` maps them to ``input_text`` / ``response``;
    that mapping applies only with this formatter, so other datasets that
    happen to carry such fields are not affected. There is no instruction
    field, so the task description is part of the template and only the
    summary is supervised:

        ``Summarize the following article in one sentence.\\n\\n``
        ``Article: <document>\\n\\nSummary:`` | `` <summary>`` (supervised)

    As in :class:`SquadFormatter`, the single space after ``Summary:`` opens
    the supervised segment so the prompt ends exactly at the colon.

    Long-tail articles: tokenization truncates from the *tail*, so an article
    that fills the context would push the summary out of the sequence and the
    sample would contribute zero loss. To keep the supervised summary
    inside ``max_seq_length`` the article is capped at ``max_document_chars``
    characters (default ``MAX_DOCUMENT_CHARS``, cut on a word boundary). 6000
    chars is ~1.5K Llama tokens, which fits seq_length=2048 together with the
    template and a ~30-token summary; it only affects the longest few percent
    of articles. Pass a larger cap for longer contexts.
    """

    PROMPT_PREFIX = "Summarize the following article in one sentence.\n\nArticle: "
    PROMPT_SUFFIX = "\n\nSummary:"
    MAX_DOCUMENT_CHARS = 6000

    def __init__(self, max_document_chars: Optional[int] = None):
        self.max_document_chars = (
            self.MAX_DOCUMENT_CHARS if max_document_chars is None else max_document_chars
        )

    def normalize(self, record: Mapping[str, Any]) -> SFTSample:
        sample = SFTSample.from_mapping(record)
        if sample.is_multi_turn:
            return sample
        input_text = sample.input_text
        if input_text is None and record.get("document") is not None:
            input_text = str(record["document"])
        response = sample.response
        if not response and record.get("summary") is not None:
            response = str(record["summary"])
        return replace(sample, input_text=input_text, response=response)

    def _clip_document(self, document: str) -> str:
        document = document.strip()
        cap = self.max_document_chars
        if len(document) <= cap:
            return document
        clipped = document[:cap]
        # Cut on a word boundary unless that would discard most of the cap.
        boundary = max(clipped.rfind(" "), clipped.rfind("\n"))
        if boundary > cap // 2:
            clipped = clipped[:boundary]
        return clipped.rstrip()

    def format_sample(self, sample: SFTSample) -> FormattedSFTSample:
        sample = collapse_messages_to_single_turn(sample)
        # The article normally arrives as ``input_text`` (from ``document``);
        # fall back to ``instruction`` for plain prompt/response records.
        document = self._clip_document(sample.input_text or sample.instruction or "")
        summary = (sample.response or "").strip()
        return FormattedSFTSample(
            segments=(
                TextSegment(text=f"{self.PROMPT_PREFIX}{document}{self.PROMPT_SUFFIX}"),
                TextSegment(text=f" {summary}", supervise=True),
            )
        )


class AlpacaFormatter(ConversationFormatter):
    """Alpaca-style prompt/response format."""

    def format_sample(self, sample: SFTSample) -> FormattedSFTSample:
        sample = collapse_messages_to_single_turn(sample)

        prompt_template = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
        )
        if sample.system_prompt:
            prompt_template = sample.system_prompt + "\n\n"

        instruction_part = f"### Instruction:\n{sample.instruction}\n\n"
        if sample.input_text:
            instruction_part += f"### Input:\n{sample.input_text}\n\n"
        instruction_part += "### Response:\n"

        return FormattedSFTSample(
            segments=(
                TextSegment(text=prompt_template + instruction_part),
                TextSegment(text=sample.response, supervise=True),
            )
        )


class ChatMLFormatter(ConversationFormatter):
    """ChatML format with assistant-only supervision."""

    def format_sample(self, sample: SFTSample) -> FormattedSFTSample:
        sample = collapse_messages_to_single_turn(sample)

        segments = []
        if sample.system_prompt:
            segments.append(TextSegment(text=f"<|im_start|>system\n{sample.system_prompt}<|im_end|>\n"))

        user_content = sample.instruction
        if sample.input_text:
            user_content = f"{sample.instruction}\n\n{sample.input_text}"

        segments.extend(
            (
                TextSegment(text=f"<|im_start|>user\n{user_content}<|im_end|>\n"),
                TextSegment(text="<|im_start|>assistant\n"),
                TextSegment(text=sample.response, supervise=True),
                TextSegment(text="<|im_end|>"),
            )
        )
        return FormattedSFTSample(segments=tuple(segments))

    def get_special_tokens(self) -> Dict[str, str]:
        """Return ChatML special tokens."""
        return {
            "im_start": "<|im_start|>",
            "im_end": "<|im_end|>",
        }


class OpenAIMessagesFormatter(ConversationFormatter):
    """OpenAI messages / multi-turn chat format."""

    supports_messages = True

    def _messages_from_sample(self, sample: SFTSample) -> Tuple[SFTMessage, ...]:
        if sample.messages:
            return sample.messages

        messages = []
        if sample.system_prompt:
            messages.append(SFTMessage(role="system", content=sample.system_prompt))

        user_content = sample.instruction
        if sample.input_text:
            user_content = f"{sample.instruction}\n\n{sample.input_text}"
        messages.append(SFTMessage(role="user", content=user_content))
        messages.append(SFTMessage(role="assistant", content=sample.response))
        return tuple(messages)

    def format_messages(self, messages: Sequence[object]) -> tuple[str, list[tuple[int, int]]]:
        """Backward-compatible helper returning text plus assistant char ranges."""
        formatted = self.format_sample(SFTSample(messages=_normalize_messages(messages)))
        return formatted.text, [(span.start, span.end) for span in formatted.supervised_char_spans]

    def format_conversation(
        self,
        instruction: str = "",
        response: str = "",
        input_text: Optional[str] = None,
        system_prompt: Optional[str] = None,
        messages: Optional[Sequence[object]] = None,
    ) -> tuple[str, int]:
        """Compatibility wrapper that preserves legacy messages behavior."""
        if messages is not None:
            formatted = self.format_sample(SFTSample(messages=_normalize_messages(messages)))
            return formatted.text, 0
        return super().format_conversation(
            instruction=instruction,
            response=response,
            input_text=input_text,
            system_prompt=system_prompt,
        )

    def format_sample(self, sample: SFTSample) -> FormattedSFTSample:
        segments = []
        for message in self._messages_from_sample(sample):
            if not message.role or not message.content:
                continue
            segments.extend(
                (
                    TextSegment(text=f"<|im_start|>{message.role}\n"),
                    TextSegment(text=message.content, supervise=message.role == "assistant"),
                    TextSegment(text="<|im_end|>\n"),
                )
            )
        return FormattedSFTSample(segments=tuple(segments))

    def get_special_tokens(self) -> Dict[str, str]:
        """Return special tokens used in this format."""
        return {
            "im_start": "<|im_start|>",
            "im_end": "<|im_end|>",
        }


def create_formatter(name: str) -> ConversationFormatter:
    """Select the formatter implementation used by Megatron SFT."""
    if name == "alpaca":
        return AlpacaFormatter()
    if name == "chatml":
        return ChatMLFormatter()
    if name in {"openai", "messages"}:
        return OpenAIMessagesFormatter()
    if name in {"squad", "bridge_squad"}:
        return SquadFormatter()
    if name == "xsum":
        return XSumFormatter()
    raise ValueError(f"Unknown formatter: {name}. Supported: alpaca, chatml, openai, messages, squad, xsum")


__all__ = [
    "AlpacaFormatter",
    "ChatMLFormatter",
    "ConversationFormatter",
    "OpenAIMessagesFormatter",
    "SquadFormatter",
    "XSumFormatter",
    "create_formatter",
]
