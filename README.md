# LiteLLM Stranded Tool Calls Guardrail

A LiteLLM custom guardrail that detects and fails stranded `tool_calls` responses from upstream providers, letting the Router count a failed deployment and retry/fallback within the same request.

## Problem

Upstream providers occasionally return HTTP 200 with:

- `finish_reason: "tool_calls"` (OpenAI) or `finish_reason: "tool_use"` (Anthropic-compatible)
- Zero valid `tool_calls` (empty array, or every tool call missing `id` or `function.name`)
- No visible text content

LiteLLM treats this as a successful response, so the Router does not retry, does not fall back to another deployment, and does not increment `allowed_fails`. Clients receive an unusable response.

Related: [LiteLLM issue #38535](https://github.com/BerriAI/litellm/issues/38535) requests a `treat_finish_reason_as_failure` option.

## Solution

`StrandedToolCallsCallback` inherits `litellm.integrations.custom_guardrail.CustomGuardrail` and is registered through LiteLLM's `guardrails:` configuration in `post_call` mode.

In LiteLLM 1.108.0:

- A `CustomLogger` deployment hook swallows ordinary exceptions.
- A `CustomGuardrail` deployment hook re-raises exceptions, so the Router treats the attempt as a deployment failure.
- `CustomGuardrail.async_post_call_success_deployment_hook` only runs when the request data contains a top-level `guardrails` list and the guardrail's event hook includes `post_call`.

On detection, the guardrail raises `litellm.InternalServerError` (HTTP 500 class), which LiteLLM's Router handles as a deployment failure:

- Every stranded response increments the selected deployment's failure count.
- The deployment enters cooldown only after the configured `allowed_fails` threshold is exceeded.
- Same-request retry/fallback follows the Router's `num_retries`, `fallbacks`, `routing_strategy`, and cooldown state.

The callback implements:

| Method | Purpose |
|---|---|
| `async_post_call_success_hook` | Non-streaming detection, invoked by the inherited `CustomGuardrail` deployment hook |
| `async_post_call_streaming_iterator_hook` | Streaming detection for proxy-level iterator hooks; buffers chunks, assembles each choice independently by `choice.index`, checks the result, and re-yields the original chunks |

### LiteLLM 1.108.0 configuration requirements

The callback alone is not enough. The LiteLLM configuration must also attach the guardrail to target model deployments:

1. Define the guardrail under top-level `guardrails:` with `mode: "post_call"`.
2. Add its name to each target deployment's `litellm_params.guardrails`.

LiteLLM's Proxy moves a request body's top-level `guardrails` field into metadata before calling the Router. The deployment hook checks top-level `request_data["guardrails"]`, so attaching `litellm_params.guardrails` to the target deployments makes the Router pass that list at the top level. `default_on: true` alone is not sufficient for this deployment hook. When calling the Router directly, passing `guardrails=["stranded-tool-calls"]` to `router.acompletion(...)` also satisfies the check.

Do not register this guardrail through `custom_callbacks:`; that path does not provide the `CustomGuardrail` deployment-hook exception propagation needed for Router retry/fallback.

## Detection Logic

Returns `True` iff any choice has all of:

1. `finish_reason` in `("tool_calls", "tool_use")` (case-insensitive, trimmed)
2. No visible content: `message.content` is `None`, empty/whitespace-only, or a list with no non-whitespace `text` fields
3. No valid tool calls: `message.tool_calls` is missing/empty, or every tool call lacks a non-empty `id` or non-empty `function.name`

Detection errors fail open (return `False`) so a malformed response does not block normal traffic.

## Configuration

```yaml
# /etc/litellm/config.yaml
general_settings:
  master_key: "sk-litellm-master-key"
  log_level: "INFO"
  drop_params: true

guardrails:
  - guardrail_name: "stranded-tool-calls"
    litellm_params:
      guardrail: "callbacks.stranded_tool_calls.StrandedToolCallsCallback"
      mode: "post_call"

router_settings:
  allowed_fails: 3
  cooldown_time: 60
  num_retries: 3
  retry_after: 5
  routing_strategy: "least-busy"

model_list:
  - model_name: "testmodel1"
    litellm_params:
      model: "orcarouter/deepseek/deepseek-v4.1-flash-1214"
      api_base: "https://api.orcarouter.ai/v1"
      api_key: "os.environ/ORCAROUTER_API_KEY"
      timeout: 60
      guardrails:
        - "stranded-tool-calls"
  - model_name: "testmodel2"
    litellm_params:
      model: "orcarouter/glm-5.3-flash"
      api_base: "https://api.orcarouter.ai/v1"
      api_key: "os.environ/ORCAROUTER_API_KEY"
      timeout: 60
      guardrails:
        - "stranded-tool-calls"
  - model_name: "testmodel3"
    litellm_params:
      model: "orcarouter/deepseek/deepseek-v4.1-flash-1214-free"
      api_base: "https://api.orcarouter.ai/v1"
      api_key: "os.environ/ORCAROUTER_API_KEY"
      timeout: 60
      guardrails:
        - "stranded-tool-calls"
```

This matches the repository `config.yaml`, which defines three separate model
groups (`testmodel1`, `testmodel2`, `testmodel3`). Each guarded deployment
increments its own failure count when it returns a stranded response. For
same-group failover, assign the same `model_name` to multiple deployments so
Router retries can select another deployment in that group; for deterministic
cross-group failover, configure `router_settings.fallbacks`.

The custom guardrail path is resolved relative to the directory containing `config.yaml`. With `/etc/litellm/config.yaml`, LiteLLM loads `/etc/litellm/callbacks/stranded_tool_calls.py` and instantiates `StrandedToolCallsCallback`.

## Installation

Option 1: install the Python package (provides `callbacks.stranded_tool_calls.StrandedToolCallsCallback`):

```bash
pip install .
```

With the package installed, `guardrail: "callbacks.stranded_tool_calls.StrandedToolCallsCallback"` resolves through Python import even when the file is not copied next to `config.yaml`.

Option 2: copy the callback next to the LiteLLM configuration:

```bash
sudo mkdir -p /etc/litellm/callbacks
sudo cp callbacks/stranded_tool_calls.py /etc/litellm/callbacks/
```

Then add the `guardrails:` entry and the per-deployment `guardrails` list shown above to `/etc/litellm/config.yaml`.

Validate the configuration:

```bash
litellm --config /etc/litellm/config.yaml --validate
```

## Testing

The test suite uses the real LiteLLM 1.108.0 Router and verifies:

- A stranded response raises `litellm.InternalServerError` through the `CustomGuardrail` deployment hook instead of being swallowed.
- The Router falls back to a healthy model within the same request.
- Same-model-group retries switch to another healthy deployment after the failed deployment enters cooldown.
- `fail_calls` increments and cooldown follows the configured `allowed_fails` threshold.
- A healthy response passes through without cooldown.
- Without a top-level `guardrails` list, the guardrail does not run.
- The LiteLLM Proxy loads `guardrails:` from YAML and applies the deployment
  guardrail over HTTP for both cross-group fallback and same-group retry.
- The Proxy rejects a stranded streaming response with HTTP 500 before emitting
  SSE chunks, while a valid streaming tool call with split ID/name fragments
  passes through to `[DONE]`.
- Streaming chunk assembly and detection behavior, including independent
  multiple-choice assembly by `choice.index`, split tool call ID/name
  fragments, repeated full values, and index-less continuation chunks.
- `config.yaml` registers the guardrail under `guardrails:` and attaches it to target deployments.

Run with pytest or directly:

```bash
pytest tests/test_stranded_tool_calls.py -v

# Direct runner (no pytest required)
python tests/test_stranded_tool_calls.py
```

The tests set `LITELLM_LOCAL_MODEL_COST_MAP=True` before importing LiteLLM so they do not fetch the remote model cost map.

The Proxy HTTP integration tests run when the LiteLLM proxy dependencies are
installed (`pip install .[dev]`). They are skipped automatically in minimal
environments that only provide the base LiteLLM package, such as the Nix source
and package checks.

## Known Limitations

### Streaming does not trigger Router retry/fallback in LiteLLM 1.108.0

For streaming calls, LiteLLM 1.108.0's `_call_post_streaming_deployment_hook` catches all exceptions, including those from `CustomGuardrail`, and returns the chunk. Therefore a raising guardrail cannot trigger Router retry or same-request fallback for a normal streaming response. The callback still provides proxy-level streaming detection through `async_post_call_streaming_iterator_hook` (which buffers and checks the assembled stream and re-yields original chunks), but Router-level `allowed_fails`/cooldown/fallback behavior is only guaranteed for non-streaming deployments.

Streaming detection must buffer the whole response before deciding, which increases time-to-first-token and memory usage in proportion to the response size. This is a deliberate trade-off for complete stranded-response detection.

At the Proxy, because the iterator hook buffers the whole stream before yielding,
a stranded streaming response is rejected with HTTP 500 before any SSE chunk is
sent. Router-level retry/fallback still does not apply to streaming calls in
LiteLLM 1.108.0.

### Same-group retries depend on cooldown and routing strategy

With `routing_strategy: "least-busy"`, an unhealthy deployment may be selected again on retries until its failure count exceeds `allowed_fails` and it enters cooldown. Size `num_retries` and `allowed_fails` accordingly when relying on same-group retry rather than cross-group `fallbacks`.

In the LiteLLM 1.108.0 Proxy, attempts within one HTTP request share
`litellm_call_id`, so failure accounting can be de-duplicated across attempts in
the same request. For deterministic same-request failover in the Proxy,
configure `router_settings.fallbacks` across model groups, or use
`allowed_fails: 0` when relying on same-group retry.

### Proxy request-body `guardrails` placement

Because the deployment hook checks top-level `request_data["guardrails"]`, configure target deployments with `litellm_params.guardrails`. Request-body `guardrails` alone is moved to metadata by the Proxy and does not satisfy the deployment hook check in LiteLLM 1.108.0.

## Requirements

- Python 3.11+
- LiteLLM 1.108.0 (`litellm>=1.108.0,<1.109.0`; verified against 1.108.0)
- No runtime dependencies beyond LiteLLM and the Python standard library

## License

Apache-2.0
