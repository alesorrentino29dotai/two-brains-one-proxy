#!/usr/bin/env bash
#
# Bootstraps a local Aider client that talks to the FastAPI gateway.
# The gateway exposes an OpenAI-compatible API on http://localhost:4000/v1,
# so Aider is configured via its OpenAI provider with a custom api-base.

set -euo pipefail

VENV_DIR=".venv-aider"
GATEWAY_BASE="http://localhost:4000/v1"
# Default to the backend that fits a 6GB GPU today. Switch to "deepseek-v2"
# (or "qwen3.6") once the big-gpu profile is running on a 32GB card.
MODEL_ALIAS="${AIDER_MODEL_ALIAS:-coder-lite}"

echo ">> Creating Python virtual environment in ${VENV_DIR} ..."
python3 -m venv "${VENV_DIR}"
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"

echo ">> Upgrading pip and installing aider-chat ..."
python -m pip install --upgrade pip
python -m pip install aider-chat

cat <<EOF

============================================================================
 Aider is installed.  Start it with the command below.

 The gateway requires no real key, but Aider/LiteLLM expect one to be set,
 so we pass a dummy value. The 'openai/' prefix tells Aider to use the
 OpenAI-compatible provider against our custom --openai-api-base.
----------------------------------------------------------------------------

  source ${VENV_DIR}/bin/activate
  export OPENAI_API_KEY=dummy-key
  aider --model openai/${MODEL_ALIAS} --openai-api-base ${GATEWAY_BASE}

 On a 32GB GPU (after \`docker compose --profile big-gpu up\`), swap the alias:
  aider --model openai/deepseek-v2 --openai-api-base ${GATEWAY_BASE}
============================================================================
EOF
