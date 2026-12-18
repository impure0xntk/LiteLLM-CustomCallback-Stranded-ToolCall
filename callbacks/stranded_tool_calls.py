"""
LiteLLM custom guardrail to detect stranded tool_calls responses.

Registered through LiteLLM's `guardrails:` configuration in `post_call` mode.
The guardrail inherits `CustomGuardrail`, whose deployment-level success hook
re-raises exceptions instead of swallowing them like a plain `CustomLogger`.
That allows the Router to count the attempt as a deployment failure and
retry/fallback within the same request.
"""

import logging
from collections.abc import AsyncIterator
from typing import Any, NoReturn

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail

logger = logging.getLogger("litellm.stranded_tool_calls")

_STRANDED_FINISH_REASONS = frozenset({"tool_calls", "tool_use"})


class StrandedToolCallsCallback(CustomGuardrail):
    """Detect and fail empty tool_calls responses to trigger Router fallback."""

    def _field(self, obj: Any, name: str) -> Any:
        if isinstance(obj, dict):
            return obj.get(name)
        return getattr(obj, name, None)

    def _extract_finish_reason(self, choice: Any) -> str | None:
        """Extract finish_reason/stop_reason from a dict or object choice."""
        finish_reason = self._field(choice, "finish_reason")
        if finish_reason is None:
            finish_reason = self._field(choice, "stop_reason")
        return finish_reason if isinstance(finish_reason, str) else None

    def _extract_message(self, choice: Any) -> Any | None:
        return self._field(choice, "message")

    def _extract_delta(self, choice: Any) -> Any | None:
        return self._field(choice, "delta")

    def _text_from_content_part(self, part: Any) -> str | None:
        if self._field(part, "type") != "text":
            return None
        text = self._field(part, "text")
        return text if isinstance(text, str) else None

    def _get_content(self, message: Any) -> str | None:
        """Return visible text content, or None when there is no visible text."""
        content = self._field(message, "content")
        if content is None:
            return None
        if isinstance(content, str):
            stripped = content.strip()
            return stripped or None
        if isinstance(content, list):
            texts = []
            for part in content:
                text = self._text_from_content_part(part)
                if text is not None and text.strip():
                    texts.append(text.strip())
            return " ".join(texts) if texts else None
        return None

    def _get_tool_calls(self, message: Any) -> list[Any] | None:
        tool_calls = self._field(message, "tool_calls")
        return tool_calls if isinstance(tool_calls, list) else None

    def _get_tool_calls_from_delta(self, delta: Any) -> list[Any] | None:
        tool_calls = self._field(delta, "tool_calls")
        return tool_calls if isinstance(tool_calls, list) else None

    def _tool_call_is_valid(self, tc: Any) -> bool:
        """A valid tool call has a non-empty id and function.name."""
        tc_id = self._field(tc, "id")
        func = self._field(tc, "function")
        tc_name = self._field(func, "name") if func is not None else None
        return bool(tc_id and tc_name and str(tc_id).strip() and str(tc_name).strip())

    def _merge_stream_fragment(self, current: Any, fragment: Any) -> Any:
        """Append streaming ID/name fragments without duplicating repeated values."""
        if not isinstance(fragment, str) or not fragment:
            return current
        if not isinstance(current, str) or not current:
            return fragment
        if fragment.startswith(current):
            return fragment
        if current.startswith(fragment):
            return current
        return current + fragment

    def _find_matching_tool_call_index(
        self,
        tool_calls: dict[int, dict[str, Any]],
        tc_id: Any,
        name: Any,
    ) -> int | None:
        if not isinstance(tc_id, str) or not tc_id:
            tc_id = None
        if not isinstance(name, str) or not name:
            name = None

        def compatible(existing: Any, fragment: str) -> bool:
            if not isinstance(existing, str) or not existing:
                return False
            return (
                existing == fragment
                or existing.startswith(fragment)
                or fragment.startswith(existing)
            )

        if tc_id is not None:
            for tool_index, entry in tool_calls.items():
                if compatible(entry.get("id"), tc_id):
                    return tool_index

        if name is not None:
            for tool_index, entry in tool_calls.items():
                if compatible(entry.get("name"), name):
                    return tool_index
        return None

    def _is_stranded_tool_calls(self, response_obj: Any) -> bool:
        """
        Return True when any choice has a tool_calls/tool_use finish reason,
        no visible content, and no valid tool call with id + function.name.
        """
        try:
            choices = self._field(response_obj, "choices")
            if not choices:
                return False

            for choice in choices:
                finish_reason = self._extract_finish_reason(choice)
                if not finish_reason:
                    continue
                if finish_reason.strip().lower() not in _STRANDED_FINISH_REASONS:
                    continue

                message = self._extract_message(choice)
                if message is None:
                    logger.debug("Stranded: no message object")
                    return True

                if self._get_content(message) is not None:
                    continue

                tool_calls = self._get_tool_calls(message)
                has_valid_tool_calls = any(
                    self._tool_call_is_valid(tc) for tc in (tool_calls or [])
                )
                if has_valid_tool_calls:
                    continue

                logger.warning(
                    "Stranded tool_calls detected",
                    extra={
                        "finish_reason": finish_reason,
                        "tool_calls_count": len(tool_calls) if tool_calls else 0,
                    },
                )
                return True

            return False
        except Exception as exc:  # noqa: BLE001
            logger.debug("Error in stranded detection: %s", exc)
            return False  # Detection errors must not block normal responses.

    def _raise_stranded(self, response: Any, request_data: dict | None, context: str) -> NoReturn:
        model = self._field(response, "model")
        if not model and isinstance(request_data, dict):
            model = request_data.get("model")
        provider = "stranded_tool_calls"
        if isinstance(request_data, dict):
            provider = str(request_data.get("custom_llm_provider") or provider)

        logger.error("Raising InternalServerError for stranded tool_calls (%s)", context)
        raise litellm.InternalServerError(
            message=(
                "Upstream returned finish_reason=tool_calls with zero valid tool_calls. "
                "Treating as deployment failure to trigger Router retry/fallback."
            ),
            llm_provider=provider,
            model=str(model or "unknown"),
        )

    async def async_post_call_success_hook(
        self,
        data: dict,
        user_api_key_dict: Any,
        response: Any,
    ) -> Any:
        """Runs through CustomGuardrail's deployment-level success hook."""
        if self._is_stranded_tool_calls(response):
            self._raise_stranded(response, data, "non-streaming")
        return response

    def _assemble_streaming_response(self, chunks: list[Any]) -> dict[str, Any]:
        """Assemble streaming chunks independently per choice index."""
        acc_by_choice: dict[int, dict[str, Any]] = {}

        for chunk in chunks:
            choices = self._field(chunk, "choices")
            if not choices:
                continue

            for position, choice in enumerate(choices):
                choice_index = self._field(choice, "index")
                if choice_index is None:
                    choice_index = position
                else:
                    try:
                        choice_index = int(choice_index)
                    except (TypeError, ValueError):
                        choice_index = position

                accumulator = acc_by_choice.setdefault(
                    choice_index,
                    {
                        "finish_reason": None,
                        "content_parts": [],
                        "tool_calls": {},
                        "next_tool_index": 0,
                        "last_tool_index": None,
                        "no_index_tool_indices": [],
                    },
                )

                chunk_finish_reason = self._extract_finish_reason(choice)
                if chunk_finish_reason and chunk_finish_reason.strip():
                    accumulator["finish_reason"] = chunk_finish_reason

                delta = self._extract_delta(choice)
                if delta is None:
                    continue

                delta_content = self._field(delta, "content")
                if isinstance(delta_content, str):
                    if delta_content:
                        accumulator["content_parts"].append(delta_content)
                elif isinstance(delta_content, list):
                    for part in delta_content:
                        text = self._text_from_content_part(part)
                        if text:
                            accumulator["content_parts"].append(text)

                tool_call_deltas = self._get_tool_calls_from_delta(delta) or []
                for tool_position, tc in enumerate(tool_call_deltas):
                    raw_idx = self._field(tc, "index")
                    tc_id = self._field(tc, "id")
                    func = self._field(tc, "function")
                    name = self._field(func, "name") if func is not None else None
                    tool_calls_by_index = accumulator["tool_calls"]

                    parsed_idx: int | None = None
                    if raw_idx is not None:
                        try:
                            parsed_idx = int(raw_idx)
                        except (TypeError, ValueError):
                            parsed_idx = None

                    if parsed_idx is not None:
                        idx = parsed_idx
                    else:
                        matched_idx = self._find_matching_tool_call_index(
                            tool_calls_by_index, tc_id, name
                        )
                        if matched_idx is not None:
                            idx = matched_idx
                        elif (
                            len(tool_call_deltas) == 1
                            and accumulator["last_tool_index"] is not None
                        ):
                            idx = accumulator["last_tool_index"]
                        elif tool_position < len(accumulator["no_index_tool_indices"]):
                            idx = accumulator["no_index_tool_indices"][tool_position]
                        else:
                            idx = accumulator["next_tool_index"]
                            accumulator["next_tool_index"] += 1
                            accumulator["no_index_tool_indices"].append(idx)

                    accumulator["last_tool_index"] = idx
                    entry = tool_calls_by_index.setdefault(idx, {})
                    if tc_id:
                        entry["id"] = self._merge_stream_fragment(entry.get("id"), tc_id)

                    if func is not None:
                        if name:
                            entry["name"] = self._merge_stream_fragment(entry.get("name"), name)
                        arguments = self._field(func, "arguments")
                        if arguments is not None:
                            previous = entry.get("arguments")
                            if isinstance(previous, str) and isinstance(arguments, str):
                                entry["arguments"] = previous + arguments
                            else:
                                entry["arguments"] = arguments

        assembled_choices = []
        for choice_index in sorted(acc_by_choice):
            accumulator = acc_by_choice[choice_index]
            assembled_tool_calls = []
            for idx in sorted(accumulator["tool_calls"]):
                entry = accumulator["tool_calls"][idx]
                tool_call: dict[str, Any] = {}
                if entry.get("id"):
                    tool_call["id"] = entry["id"]
                function: dict[str, Any] = {}
                if entry.get("name"):
                    function["name"] = entry["name"]
                if entry.get("arguments") is not None:
                    function["arguments"] = entry["arguments"]
                if function:
                    tool_call["function"] = function
                if tool_call:
                    assembled_tool_calls.append(tool_call)

            assembled_choices.append(
                {
                    "index": choice_index,
                    "finish_reason": accumulator["finish_reason"],
                    "message": {
                        "content": "".join(accumulator["content_parts"]) or None,
                        "tool_calls": assembled_tool_calls,
                    },
                }
            )

        return {"choices": assembled_choices}

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: Any,
        response: AsyncIterator[Any] | None,
        request_data: dict | None,
    ) -> AsyncIterator[Any]:
        """
        Buffer streaming chunks and inspect the assembled choice.

        LiteLLM 1.108.0 swallows exceptions from streaming deployment hooks, so
        this hook can reject the proxy response but cannot trigger Router retry
        or same-request fallback for streaming calls.
        """
        chunks: list[Any] = []
        if response is not None:
            async for chunk in response:
                chunks.append(chunk)

        try:
            assembled = self._assemble_streaming_response(chunks)
            if self._is_stranded_tool_calls(assembled):
                self._raise_stranded(assembled, request_data, "streaming")
        except litellm.InternalServerError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.debug("Streaming assembly error, passing through: %s", exc)

        for chunk in chunks:
            yield chunk
