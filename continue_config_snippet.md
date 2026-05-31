# Continue.dev config — routing through the FastAPI gateway

Inject the snippet below into `~/.continue/config.json`. It wires Continue's
**Chat** and **Tab Autocomplete** to the `qwen3.6` alias served by the gateway
at `http://localhost:4000/v1`.

The gateway is OpenAI-compatible, so Continue's built-in `openai` provider is
used with a custom `apiBase`. No real key is needed, but Continue requires the
field to be present, so a dummy value is supplied.

```json
{
  "models": [
    {
      "title": "Qwen3.6 (Local Gateway)",
      "provider": "openai",
      "model": "qwen3.6",
      "apiBase": "http://localhost:4000/v1",
      "apiKey": "dummy-key",
      "useLegacyCompletionsEndpoint": false
    }
  ],
  "tabAutocompleteModel": {
    "title": "Qwen3.6 Autocomplete",
    "provider": "openai",
    "model": "qwen3.6",
    "apiBase": "http://localhost:4000/v1",
    "apiKey": "dummy-key"
  },
  "tabAutocompleteOptions": {
    "maxPromptTokens": 1024,
    "debounceDelay": 300
  }
}
```

## Notes

- `config.json` must contain a single top-level object. If you already have a
  config, merge these keys into it rather than pasting a second object —
  append the model to the existing `models` array and set/replace the
  `tabAutocompleteModel` key.
- To switch Chat to the coder backend instead, add a second entry to `models`
  with `"model": "deepseek-v2"` (the gateway routes it automatically).
- Newer Continue installs use `config.yaml`. The equivalent there is:

  ```yaml
  models:
    - name: Qwen3.6 (Local Gateway)
      provider: openai
      model: qwen3.6
      apiBase: http://localhost:4000/v1
      apiKey: dummy-key
      roles: [chat, autocomplete]
  ```
