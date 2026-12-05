#!/usr/bin/env bash

# ===== Settings: edit these before use ==================================================
HF_TOKEN="PASTE_YOUR_HF_TOKEN_HERE"     # Hugging Face API key (huggingface.co/settings/tokens)
REGISTRY_ADDRESS="127.0.0.1:8000"       # the HLT-DOT registry server, HOST:PORT
ENV_NAME="hlt-dot-client"                  # the conda environment to create and use
# Do not commit this file with a real key in it.
# ========================================================================================

# Set up and run the HLT-DOT client (Linux / macOS). Standalone: everything is
# downloaded while it runs, and hltdot itself is installed from PyPI.
#
#   bash execute.sh [--setup] [--run REPLAY] [--clear] [options]
#
# Steps (give any combination; they always run in this order):
#   --setup            1 conda env "hlt-dot-client" (installs Miniforge first if conda is missing)
#                      2 the CUDA build of torch, when an NVIDIA GPU is found
#                      3 hltdot from PyPI
#                      4 save the registry address
#                      5 set the Hugging Face API key (stored once on this machine)
#   --run REPLAY       replay a conversation: demo.minimal, demo.afraid,
#                      demo.a_long_day_base, demo.a_long_day_steered, or a .json path
#   --clear            delete EVERY model in the Hugging Face cache, so the next run
#                      with another model starts with free disk space. The HF login is
#                      kept. The cache is shared: on a machine that also runs the
#                      HLT-DOT server, its models are deleted too.
#
# Options:
#   --registry HOST:PORT   with --setup: the address to save (default: REGISTRY_ADDRESS above);
#                          with --run: stream to this registry instead of choosing one
#   --model KEY            with --run: the model (otherwise you choose it when it starts)
#   --hf-token TOKEN       with --setup: the HF API key, in place of HF_TOKEN above. Editing
#                          HF_TOKEN keeps the key out of your shell history
#   --debug | --info       with --run: what hltdot shows under each reply
#
# Examples:
#   bash execute.sh --setup --registry 10.0.0.4:8000
#   bash execute.sh --run demo.afraid --debug
#   bash execute.sh --setup --run demo.afraid --clear
#
# Long runs: put the whole script in the background, with the model and registry given
# (there is no terminal to choose them in) and the output in a log file:
#   nohup bash execute.sh --run demo.a_long_day_base --model qwen_3_1p7b \
#         --registry 10.0.0.4:8000 --debug --clear > hltdot_run.log 2>&1 &
#   tail -f hltdot_run.log
set -euo pipefail

PY_VERSION="3.12"
TORCH="torch==2.6.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu126"
MINIFORGE_DIR="$HOME/miniforge3"
DEFAULT_REGISTRY="$REGISTRY_ADDRESS"
[ "$HF_TOKEN" = "PASTE_YOUR_HF_TOKEN_HERE" ] && HF_TOKEN=""     # placeholder not filled in

usage() { sed -n '/^# Set up and run/,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit "${1:-0}"; }
step() { printf '\n==> %s\n' "$*"; }
fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

# --- arguments ------------------------------------------------------------------------
SETUP=0; CLEAR=0; REPLAY=""; MODEL=""; REGISTRY=""; OUTPUT=""
while [ $# -gt 0 ]; do
    case "$1" in
        --setup)    SETUP=1 ;;
        --clear)    CLEAR=1 ;;
        --run)      [ $# -ge 2 ] || fail "--run needs a replay, e.g. --run demo.afraid"; REPLAY="$2"; shift ;;
        --model)    [ $# -ge 2 ] || fail "--model needs a key"; MODEL="$2"; shift ;;
        --registry) [ $# -ge 2 ] || fail "--registry needs HOST:PORT"; REGISTRY="$2"; shift ;;
        --hf-token) [ $# -ge 2 ] || fail "--hf-token needs a token"; HF_TOKEN="$2"; shift ;;
        --debug|--info) OUTPUT="$1" ;;
        -h|--help)  usage 0 ;;
        *)          printf 'unknown option: %s\n\n' "$1" >&2; usage 1 ;;
    esac
    shift
done
[ "$SETUP" = 1 ] || [ -n "$REPLAY" ] || [ "$CLEAR" = 1 ] || usage 1
# the HF libraries read HF_TOKEN themselves, so runs can download gated models with it too
if [ -n "$HF_TOKEN" ]; then export HF_TOKEN; fi

# --- conda ----------------------------------------------------------------------------
find_conda() {
    if command -v conda >/dev/null 2>&1; then CONDA_BASE="$(conda info --base)"
    elif [ -x "$MINIFORGE_DIR/bin/conda" ]; then CONDA_BASE="$MINIFORGE_DIR"
    else return 1; fi
    # shellcheck disable=SC1091
    source "$CONDA_BASE/etc/profile.d/conda.sh"
}
env_exists() { conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; }
activate_env() {
    find_conda && env_exists || fail "the '$ENV_NAME' environment is not set up yet: run with --setup first"
    conda activate "$ENV_NAME"
}

# --- --setup --------------------------------------------------------------------------
if [ "$SETUP" = 1 ]; then
    step "Setup 1/5: conda environment '$ENV_NAME' (Python $PY_VERSION)"
    if ! find_conda; then
        echo "conda not found: installing Miniforge into $MINIFORGE_DIR"
        installer="$(mktemp -d)/miniforge.sh"
        curl -fsSL -o "$installer" \
            "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
        bash "$installer" -b -p "$MINIFORGE_DIR"
        rm -f "$installer"
        find_conda || fail "Miniforge did not install"
    fi
    if env_exists; then echo "environment '$ENV_NAME' already exists; reusing it"
    else conda create -y -n "$ENV_NAME" "python=$PY_VERSION"; fi
    conda activate "$ENV_NAME"
    python -m pip install --upgrade pip

    step "Setup 2/5: PyTorch"
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
        python -m pip install "$TORCH" --index-url "$TORCH_INDEX"
    else
        echo "no NVIDIA GPU found: the CPU build of torch is installed with hltdot in step 3"
    fi

    step "Setup 3/5: hltdot from PyPI"
    python -m pip install --upgrade hltdot
    python -c "import importlib.metadata as m, torch; print('hltdot', m.version('hltdot'), '| torch', torch.__version__, '| GPU:', torch.cuda.is_available())"

    step "Setup 4/5: registry ${REGISTRY:-$DEFAULT_REGISTRY}"
    hltdot --registry "${REGISTRY:-$DEFAULT_REGISTRY}"

    step "Setup 5/5: Hugging Face API key"
    if [ -n "$HF_TOKEN" ]; then
        hf auth login --token "$HF_TOKEN" --force
    elif hf auth whoami >/dev/null 2>&1; then
        echo "already signed in to Hugging Face; keeping that key"
    elif [ -t 0 ]; then
        echo "paste a token from https://huggingface.co/settings/tokens"
        hf auth login
    else
        echo "skipped: no key given (fill in HF_TOKEN at the top, or use --hf-token). The ungated models still work."
    fi
    echo "For the gated models (gemma, llama), also accept the license on the model's Hugging Face page."
fi

# --- --run ----------------------------------------------------------------------------
if [ -n "$REPLAY" ]; then
    [ "$SETUP" = 1 ] || activate_env
    args=(--replay "$REPLAY")
    [ -n "$MODEL" ] && args+=(--model "$MODEL")
    [ -n "$REGISTRY" ] && args+=(--to "$REGISTRY")
    [ -n "$OUTPUT" ] && args+=("$OUTPUT")
    if [ ! -t 0 ] && { [ -z "$MODEL" ] || [ -z "$REGISTRY" ]; }; then
        echo "note: no terminal to choose in; give --model and --registry, or the defaults are used"
    fi
    step "Run: hltdot ${args[*]}"
    export PYTHONUNBUFFERED=1          # so a log file fills as the run goes
    hltdot "${args[@]}"
fi

# --- --clear --------------------------------------------------------------------------
if [ "$CLEAR" = 1 ]; then
    [ -n "$REPLAY" ] || [ "$SETUP" = 1 ] || activate_env
    step "Clear: every model in the Hugging Face cache"
    models=()
    while IFS= read -r m; do [ -n "$m" ] && models+=("$m"); done < <(hf cache ls -q -f type=model)
    if [ ${#models[@]} -eq 0 ]; then
        echo "the cache holds no models"
    else
        printf '  %s\n' "${models[@]}"
        hf cache rm "${models[@]}" -y
    fi
fi

# --- how to use, after a setup -----------------------------------------------------------
if [ "$SETUP" = 1 ]; then
    cat <<EOF

========================================================================================
Setup done. Next:

  Replay a demo (you choose the model and the registry when it starts):
    bash $0 --run demo.afraid --debug

  Chat interactively:
    source "$CONDA_BASE/etc/profile.d/conda.sh" && conda activate $ENV_NAME
    hltdot

  Long runs in the background, with a log (give the model and the registry, since
  there is no terminal to choose them in):
    nohup bash $0 --run demo.a_long_day_base --model qwen_3_1p7b \\
          --registry ${REGISTRY:-$DEFAULT_REGISTRY} --debug --clear > hltdot_run.log 2>&1 &
    tail -f hltdot_run.log        # Ctrl+C stops following the log, not the run

  Demos: demo.minimal, demo.afraid, demo.a_long_day_base, demo.a_long_day_steered
  Models: hltdot --help, or https://pypi.org/project/hltdot/
========================================================================================
EOF
fi
