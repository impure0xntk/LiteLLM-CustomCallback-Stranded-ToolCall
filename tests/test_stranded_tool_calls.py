#!/usr/bin/env python3
"""
Tests for the stranded_tool_calls LiteLLM guardrail.

Run with pytest:
    pytest tests/test_stranded_tool_calls.py -v

Or directly:
    python tests/test_stranded_tool_calls.py
"""

import asyncio
import importlib
import os
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import litellm  # noqa: E402
from litellm import CustomLLM, Router  # noqa: E402
from litellm.integrations.custom_guardrail import CustomGuardrail  # noqa: E402
from litellm.router_utils.cooldown_handlers import get_cooldown_deployments  # noqa: E402
from litellm.types.utils import Choices, Message, ModelResponse  # noqa: E402

from callbacks import stranded_tool_calls  # noqa: E402

GUARDRAIL_NAME = "stranded-tool-calls"
TEST_PROVIDER = "stranded-test"


class _Obj:
    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)


def _make_guardrail(mode: str = "post_call") -> stranded_tool_calls.StrandedToolCallsCallback:
    return stranded_tool_calls.StrandedToolCallsCallback(
        guardrail_name=GUARDRAIL_NAME,
        event_hook=mode,
    )


def _make_response(
    finish_reason: str = "stop",
    content: str | None = "",
    tool_calls: list[dict[str, Any]] | None = None,
    model: str = "test-model",
) -> ModelResponse:
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason=finish_reason,
                message=Message(content=content, role="assistant", tool_calls=tool_calls),
            )
        ],
        model=model,
    )


def _stranded_response(model: str = "test-model") -> ModelResponse:
    return _make_response(finish_reason="tool_calls", content="", model=model)


def _assert_raises(exc_type: type[BaseException], fn) -> BaseException:
    try:
        fn()
    except exc_type as exc:
        return exc
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


class _RoutingTestLLM(CustomLLM):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def acompletion(self, *args: Any, **kwargs: Any) -> ModelResponse:
        model = str(kwargs.get("model") or (args[0] if args else ""))
        self.calls.append(model)
        if "bad" in model:
            return _stranded_response(model="bad")
        return _make_response(finish_reason="stop", content="fallback healthy", model="good")


@contextmanager
def _router_environment(
    guardrail: stranded_tool_calls.StrandedToolCallsCallback | None,
    handler: _RoutingTestLLM,
    *,
    attach_guardrails: bool = True,
    fallback: bool = True,
    same_group: bool = False,
    allowed_fails: int = 0,
    cooldown_time: int = 60,
    num_retries: int = 0,
    routing_strategy: str = "simple-shuffle",
):
    old_callbacks = list(litellm.callbacks)
    old_provider_map = getattr(litellm, "custom_provider_map", None)
    old_custom_providers = list(getattr(litellm, "_custom_providers", []))

    litellm.custom_provider_map = [{"provider": TEST_PROVIDER, "custom_handler": handler}]
    if hasattr(litellm, "_custom_providers"):
        litellm._custom_providers = [*old_custom_providers, TEST_PROVIDER]
    if guardrail is not None:
        litellm.logging_callback_manager.add_litellm_callback(guardrail)

    bad_params: dict[str, Any] = {
        "model": f"{TEST_PROVIDER}/bad",
        "api_key": "test-key",
    }
    good_params: dict[str, Any] = {
        "model": f"{TEST_PROVIDER}/good",
        "api_key": "test-key",
    }
    if attach_guardrails:
        bad_params["guardrails"] = [GUARDRAIL_NAME]
        good_params["guardrails"] = [GUARDRAIL_NAME]

    if same_group:
        model_list = [
            {
                "model_name": "shared-group",
                "litellm_params": bad_params,
                "model_info": {"id": "bad-deployment"},
            },
            {
                "model_name": "shared-group",
                "litellm_params": good_params,
                "model_info": {"id": "good-deployment"},
            },
        ]
        fallbacks = []
    else:
        model_list = [
            {
                "model_name": "bad-group",
                "litellm_params": bad_params,
                "model_info": {"id": "bad-deployment"},
            },
            {
                "model_name": "good-group",
                "litellm_params": good_params,
                "model_info": {"id": "good-deployment"},
            },
        ]
        fallbacks = [{"bad-group": ["good-group"]}] if fallback else []

    try:
        router = Router(
            model_list=model_list,
            fallbacks=fallbacks,
            routing_strategy=routing_strategy,
            num_retries=num_retries,
            allowed_fails=allowed_fails,
            cooldown_time=cooldown_time,
        )
        yield router
    finally:
        litellm.callbacks[:] = old_callbacks
        if old_provider_map is not None:
            litellm.custom_provider_map = old_provider_map
        if hasattr(litellm, "_custom_providers"):
            litellm._custom_providers = old_custom_providers


def _collect_stream(guardrail, chunks: list[Any], request_data: dict[str, Any]) -> list[Any]:
    async def source():
        for chunk in chunks:
            yield chunk

    async def collect() -> list[Any]:
        collected = []
        async for chunk in guardrail.async_post_call_streaming_iterator_hook(
            user_api_key_dict=None,
            response=source(),
            request_data=request_data,
        ):
            collected.append(chunk)
        return collected

    return asyncio.run(collect())


# ---------------------------------------------------------------------------
# Detection unit tests
# ---------------------------------------------------------------------------


def test_stranded_empty_tool_calls() -> None:
    callback = _make_guardrail()
    assert callback._is_stranded_tool_calls(_stranded_response()) is True


def test_stranded_missing_message() -> None:
    callback = _make_guardrail()
    response = _Obj(choices=[_Obj(finish_reason="tool_calls", message=None)])
    assert callback._is_stranded_tool_calls(response) is True


def test_valid_tool_call() -> None:
    callback = _make_guardrail()
    response = _make_response(
        finish_reason="tool_calls",
        content="",
        tool_calls=[{"id": "call_123", "type": "function", "function": {"name": "test_func"}}],
    )
    assert callback._is_stranded_tool_calls(response) is False


def test_tool_call_missing_id_is_stranded() -> None:
    callback = _make_guardrail()
    response = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {"name": "test_func"}}],
                },
            }
        ]
    }
    assert callback._is_stranded_tool_calls(response) is True


def test_tool_call_missing_function_name_is_stranded() -> None:
    callback = _make_guardrail()
    response = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "call_123", "function": {}}],
                },
            }
        ]
    }
    assert callback._is_stranded_tool_calls(response) is True


def test_tool_call_empty_strings_are_invalid() -> None:
    callback = _make_guardrail()
    response = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "  ", "function": {"name": "  "}}],
                },
            }
        ]
    }
    assert callback._is_stranded_tool_calls(response) is True


def test_multiple_tool_calls_one_valid_is_not_stranded() -> None:
    callback = _make_guardrail()
    response = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"id": "call_bad", "function": {"name": "valid_func"}},
                        {"id": "call_123", "function": {"name": "valid_func"}},
                    ],
                },
            }
        ]
    }
    assert callback._is_stranded_tool_calls(response) is False


def test_multiple_tool_calls_all_invalid_is_stranded() -> None:
    callback = _make_guardrail()
    response = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "valid_func"}},
                        {"id": "call_123"},
                    ],
                },
            }
        ]
    }
    assert callback._is_stranded_tool_calls(response) is True


def test_visible_content_is_not_stranded() -> None:
    callback = _make_guardrail()
    response = _make_response(finish_reason="tool_calls", content="I'll help you")
    assert callback._is_stranded_tool_calls(response) is False


def test_whitespace_only_content_is_stranded() -> None:
    callback = _make_guardrail()
    response = _make_response(finish_reason="tool_calls", content="  \n\t  ")
    assert callback._is_stranded_tool_calls(response) is True


def test_content_list_with_text_is_not_stranded() -> None:
    callback = _make_guardrail()
    response = _Obj(
        choices=[
            _Obj(
                finish_reason="tool_calls",
                message=_Obj(content=[{"type": "text", "text": "Hello"}], tool_calls=[]),
            )
        ]
    )
    assert callback._is_stranded_tool_calls(response) is False


def test_content_list_without_text_is_stranded() -> None:
    callback = _make_guardrail()
    response = _Obj(
        choices=[
            _Obj(
                finish_reason="tool_calls",
                message=_Obj(content=[{"type": "image", "url": "..."}], tool_calls=[]),
            )
        ]
    )
    assert callback._is_stranded_tool_calls(response) is True


def test_anthropic_stop_reason_tool_use_is_stranded() -> None:
    callback = _make_guardrail()
    response = {
        "choices": [
            {"finish_reason": "tool_use", "message": {"content": "", "tool_calls": []}}
        ]
    }
    assert callback._is_stranded_tool_calls(response) is True


def test_finish_reasons_are_case_insensitive() -> None:
    callback = _make_guardrail()
    for finish_reason in ("TOOL_CALLS", "Tool_Use"):
        response = {
            "choices": [
                {"finish_reason": finish_reason, "message": {"content": "", "tool_calls": []}}
            ]
        }
        assert callback._is_stranded_tool_calls(response) is True


def test_normal_completion_is_not_stranded() -> None:
    callback = _make_guardrail()
    response = _make_response(finish_reason="stop", content="Hello world")
    assert callback._is_stranded_tool_calls(response) is False


def test_empty_and_none_choices_are_not_stranded() -> None:
    callback = _make_guardrail()
    assert callback._is_stranded_tool_calls(_Obj(choices=[])) is False
    assert callback._is_stranded_tool_calls(_Obj(choices=None)) is False


def test_multiple_choices_any_stranded_is_detected() -> None:
    callback = _make_guardrail()
    response = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "call_1", "function": {"name": "valid"}}],
                },
            },
            {"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": []}},
        ]
    }
    assert callback._is_stranded_tool_calls(response) is True


def test_detection_errors_fail_open() -> None:
    callback = _make_guardrail()

    class BrokenResponse:
        @property
        def choices(self):
            raise ValueError("Broken response")

    assert callback._is_stranded_tool_calls(BrokenResponse()) is False


# ---------------------------------------------------------------------------
# Guardrail hook tests
# ---------------------------------------------------------------------------


def test_guardrail_is_custom_guardrail() -> None:
    callback = _make_guardrail()
    assert isinstance(callback, CustomGuardrail)
    assert "async_post_call_success_deployment_hook" not in type(callback).__dict__


def test_post_call_success_hook_raises_internal_server_error() -> None:
    callback = _make_guardrail()
    response = _stranded_response(model="test-model")
    exc = _assert_raises(
        litellm.InternalServerError,
        lambda: asyncio.run(
            callback.async_post_call_success_hook(
                data={"model": "test-model"},
                user_api_key_dict=None,
                response=response,
            )
        ),
    )
    assert exc.status_code == 500
    assert exc.model == "test-model"
    assert exc.llm_provider


def test_post_call_success_hook_returns_healthy_response() -> None:
    callback = _make_guardrail()
    response = _make_response(content="healthy")

    async def call_hook():
        return await callback.async_post_call_success_hook(
            data={"model": "test-model"},
            user_api_key_dict=None,
            response=response,
        )

    assert asyncio.run(call_hook()) is response


def test_inherited_deployment_hook_requires_guardrails_list() -> None:
    callback = _make_guardrail()
    response = _stranded_response()

    async def call_deployment_hook(request_data: dict[str, Any]):
        return await callback.async_post_call_success_deployment_hook(
            request_data=request_data,
            response=response,
            call_type=None,
        )

    assert asyncio.run(call_deployment_hook({})) is None

    exc = _assert_raises(
        litellm.InternalServerError,
        lambda: asyncio.run(
            call_deployment_hook({"guardrails": [GUARDRAIL_NAME], "model": "test-model"})
        ),
    )
    assert exc.status_code == 500


def test_deployment_hook_requires_post_call_mode() -> None:
    callback = _make_guardrail(mode="pre_call")
    response = _stranded_response()

    async def call_deployment_hook():
        return await callback.async_post_call_success_deployment_hook(
            request_data={"guardrails": [GUARDRAIL_NAME], "model": "test-model"},
            response=response,
            call_type=None,
        )

    assert asyncio.run(call_deployment_hook()) is None


# ---------------------------------------------------------------------------
# Real Router integration tests (LiteLLM 1.108.0)
# ---------------------------------------------------------------------------


def test_router_fallback_on_stranded_response() -> None:
    guardrail = _make_guardrail()
    handler = _RoutingTestLLM()

    with _router_environment(guardrail, handler) as router:
        response = asyncio.run(
            router.acompletion(
                model="bad-group",
                messages=[{"role": "user", "content": "hello"}],
            )
        )
        assert response.choices[0].message.content == "fallback healthy"
        assert handler.calls == ["bad", "good"]
        assert sum(router.fail_calls.values()) == 1
        cooldown = get_cooldown_deployments(
            litellm_router_instance=router,
            parent_otel_span=None,
        )
        assert "bad-deployment" in cooldown


def test_router_same_group_retry_switches_to_healthy_deployment() -> None:
    guardrail = _make_guardrail()
    handler = _RoutingTestLLM()

    with _router_environment(
        guardrail,
        handler,
        same_group=True,
        fallback=False,
        allowed_fails=1,
        cooldown_time=60,
        num_retries=3,
        routing_strategy="least-busy",
    ) as router:
        response = asyncio.run(
            router.acompletion(
                model="shared-group",
                messages=[{"role": "user", "content": "hello"}],
            )
        )
        assert response.choices[0].message.content == "fallback healthy"
        assert handler.calls == ["bad", "bad", "good"]
        assert sum(router.fail_calls.values()) == 2
        assert "bad-deployment" in get_cooldown_deployments(
            litellm_router_instance=router,
            parent_otel_span=None,
        )


def test_router_first_failure_increments_fail_count_without_immediate_cooldown() -> None:
    guardrail = _make_guardrail()
    handler = _RoutingTestLLM()

    with _router_environment(
        guardrail,
        handler,
        same_group=True,
        fallback=False,
        allowed_fails=3,
        cooldown_time=60,
        num_retries=0,
        routing_strategy="least-busy",
    ) as router:
        _assert_raises(
            litellm.InternalServerError,
            lambda: asyncio.run(
                router.acompletion(
                    model="shared-group",
                    messages=[{"role": "user", "content": "hello"}],
                )
            ),
        )
        assert sum(router.fail_calls.values()) == 1
        assert (
            get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
            == []
        )


def test_router_returns_healthy_response_without_failures() -> None:
    guardrail = _make_guardrail()
    handler = _RoutingTestLLM()

    with _router_environment(guardrail, handler) as router:
        response = asyncio.run(
            router.acompletion(
                model="good-group",
                messages=[{"role": "user", "content": "hello"}],
            )
        )
        assert response.choices[0].message.content == "fallback healthy"
        assert handler.calls == ["good"]
        assert sum(router.fail_calls.values()) == 0
        assert (
            get_cooldown_deployments(litellm_router_instance=router, parent_otel_span=None)
            == []
        )


def test_router_propagates_stranded_error_without_fallback() -> None:
    guardrail = _make_guardrail()
    handler = _RoutingTestLLM()

    with _router_environment(guardrail, handler, fallback=False) as router:
        exc = _assert_raises(
            litellm.InternalServerError,
            lambda: asyncio.run(
                router.acompletion(
                    model="bad-group",
                    messages=[{"role": "user", "content": "hello"}],
                )
            ),
        )
        assert exc.status_code == 500
        assert handler.calls == ["bad"]


def test_router_without_guardrails_returns_stranded_response() -> None:
    guardrail = _make_guardrail()
    handler = _RoutingTestLLM()

    with _router_environment(guardrail, handler, attach_guardrails=False) as router:
        response = asyncio.run(
            router.acompletion(
                model="bad-group",
                messages=[{"role": "user", "content": "hello"}],
            )
        )
        assert handler.calls == ["bad"]
        assert response.choices[0].finish_reason == "tool_calls"
        assert not response.choices[0].message.tool_calls
        assert sum(router.fail_calls.values()) == 0


def test_router_direct_guardrails_argument_triggers_fallback() -> None:
    guardrail = _make_guardrail()
    handler = _RoutingTestLLM()

    with _router_environment(
        guardrail,
        handler,
        attach_guardrails=False,
    ) as router:
        response = asyncio.run(
            router.acompletion(
                model="bad-group",
                messages=[{"role": "user", "content": "hello"}],
                guardrails=[GUARDRAIL_NAME],
            )
        )
        assert response.choices[0].message.content == "fallback healthy"
        assert handler.calls == ["bad", "good"]


def test_router_pre_call_mode_does_not_detect_on_success() -> None:
    guardrail = _make_guardrail(mode="pre_call")
    handler = _RoutingTestLLM()

    with _router_environment(guardrail, handler) as router:
        response = asyncio.run(
            router.acompletion(
                model="bad-group",
                messages=[{"role": "user", "content": "hello"}],
            )
        )
        assert handler.calls == ["bad"]
        assert response.choices[0].finish_reason == "tool_calls"


# ---------------------------------------------------------------------------
# Streaming assembly tests
# ---------------------------------------------------------------------------


def test_assemble_streaming_accumulates_tool_calls_across_chunks() -> None:
    callback = _make_guardrail()
    chunks = [
        {
            "choices": [
                {
                    "finish_reason": None,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "function": {"name": "func1", "arguments": '{"a":'},
                            }
                        ]
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": "1}"}},
                            {"index": 1, "id": "call_2", "function": {"name": "func2"}},
                        ]
                    },
                }
            ]
        },
        {},
    ]

    assembled = callback._assemble_streaming_response(chunks)
    assert assembled["choices"][0]["finish_reason"] == "tool_calls"
    assert callback._is_stranded_tool_calls(assembled) is False
    tool_calls = assembled["choices"][0]["message"]["tool_calls"]
    assert [tc["id"] for tc in tool_calls] == ["call_1", "call_2"]
    assert tool_calls[0]["function"]["arguments"] == '{"a":1}'


def test_assemble_streaming_empty_tool_calls_is_stranded() -> None:
    callback = _make_guardrail()
    chunks = [
        {"choices": [{"finish_reason": None, "delta": {"tool_calls": []}}]},
        {"choices": [{"finish_reason": "tool_calls", "delta": {}}]},
    ]
    assembled = callback._assemble_streaming_response(chunks)
    assert callback._is_stranded_tool_calls(assembled) is True


def test_assemble_streaming_content_is_not_stranded() -> None:
    callback = _make_guardrail()
    chunks = [
        {"choices": [{"finish_reason": None, "delta": {"content": "Hello"}}]},
        {"choices": [{"finish_reason": "tool_calls", "delta": {"content": " world"}}]},
    ]
    assembled = callback._assemble_streaming_response(chunks)
    assert callback._is_stranded_tool_calls(assembled) is False


def test_assemble_streaming_multiple_choices_are_independent() -> None:
    callback = _make_guardrail()
    chunks = [
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": None,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "call_0", "function": {"name": "func_0"}}
                        ]
                    },
                },
                {
                    "index": 1,
                    "finish_reason": None,
                    "delta": {"content": "only choice one"},
                },
            ]
        },
        {
            "choices": [
                {"index": 0, "finish_reason": "tool_calls", "delta": {}},
                {"index": 1, "finish_reason": "stop", "delta": {}},
            ]
        },
    ]

    assembled = callback._assemble_streaming_response(chunks)
    assert len(assembled["choices"]) == 2
    choice_zero, choice_one = assembled["choices"]
    assert choice_zero["index"] == 0
    assert choice_zero["finish_reason"] == "tool_calls"
    assert choice_zero["message"]["content"] is None
    assert choice_zero["message"]["tool_calls"][0]["id"] == "call_0"
    assert choice_one["index"] == 1
    assert choice_one["finish_reason"] == "stop"
    assert choice_one["message"]["content"] == "only choice one"
    assert choice_one["message"]["tool_calls"] == []
    assert callback._is_stranded_tool_calls(assembled) is False


def test_assemble_streaming_multiple_choices_detects_stranded_choice() -> None:
    callback = _make_guardrail()
    chunks = [
        {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "call_0", "function": {"name": "func_0"}}
                        ]
                    },
                },
                {
                    "index": 1,
                    "finish_reason": "tool_calls",
                    "delta": {"tool_calls": []},
                },
            ]
        }
    ]

    assembled = callback._assemble_streaming_response(chunks)
    assert len(assembled["choices"]) == 2
    assert assembled["choices"][0]["message"]["tool_calls"][0]["id"] == "call_0"
    assert assembled["choices"][1]["message"]["tool_calls"] == []
    assert callback._is_stranded_tool_calls(assembled) is True


def test_streaming_iterator_hook_raises_for_stranded_response() -> None:
    callback = _make_guardrail()
    chunks = [
        {"choices": [{"finish_reason": None, "delta": {"tool_calls": []}}]},
        {"choices": [{"finish_reason": "tool_calls", "delta": {}}]},
    ]
    exc = _assert_raises(
        litellm.InternalServerError,
        lambda: _collect_stream(callback, chunks, {"model": "test-model"}),
    )
    assert exc.status_code == 500


def test_streaming_iterator_hook_yields_original_chunks() -> None:
    callback = _make_guardrail()
    chunks = [
        {
            "choices": [
                {
                    "finish_reason": None,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "call_1", "function": {"name": "func1"}}
                        ]
                    },
                }
            ]
        },
        {"choices": [{"finish_reason": "tool_calls", "delta": {}}]},
    ]
    result = _collect_stream(callback, chunks, {"model": "test-model"})
    assert result == chunks
    assert result[0] is chunks[0]


# ---------------------------------------------------------------------------
# Configuration test
# ---------------------------------------------------------------------------


def test_config_uses_guardrails_and_applies_to_target_models() -> None:
    import yaml

    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    assert "custom_callbacks" not in config

    guardrails = config["guardrails"]
    matching = [g for g in guardrails if g.get("guardrail_name") == GUARDRAIL_NAME]
    assert len(matching) == 1
    params = matching[0]["litellm_params"]
    assert params["guardrail"] == "callbacks.stranded_tool_calls.StrandedToolCallsCallback"
    assert params["mode"] == "post_call"
    module_path, class_name = params["guardrail"].rsplit(".", 1)
    guardrail_class = getattr(importlib.import_module(module_path), class_name)
    assert issubclass(guardrail_class, CustomGuardrail)

    for deployment in config["model_list"]:
        assert GUARDRAIL_NAME in deployment["litellm_params"].get("guardrails", [])


def _run_all_tests() -> int:
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    passed = 0
    failed = 0
    for test in tests:
        try:
            test()
            print(f"[PASS] {test.__name__}")
            passed += 1
        except BaseException:  # noqa: BLE001
            print(f"[FAIL] {test.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\nResults: {passed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    raise SystemExit(_run_all_tests())
