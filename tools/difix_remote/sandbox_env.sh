# sandbox_env.sh - sourced by every remote script of the Difix test (never executed alone).
#
# What:  defines the sandbox path and points EVERY cache and temp location into it, plus a
#        helper that appends entries to the sandbox manifest.
# Why:   the remote workstation is shared and not ours. Rule 1 of the task: nothing may land
#        outside the sandbox folder, so pip, uv, Hugging Face, PyTorch, Triton,
#        the CUDA JIT cache, matplotlib and temporary files are all redirected here. Deleting
#        the sandbox folder then removes every trace of this test.
# How it connects: setup_env.sh, smoke_test.sh, run_difix.sh source it first.

export SANDBOX="${DIFIX_SANDBOX:-$HOME/difix_sandbox}"   # another name: set DIFIX_SANDBOX
case "$SANDBOX" in "$HOME"/difix_sandbox|"$HOME"/difix_sandbox_*) ;; *) echo "DIFIX_SANDBOX must be ~/difix_sandbox or ~/difix_sandbox_*" >&2; exit 1 ;; esac

export HF_HOME="$SANDBOX/cache/hf"                       # Hugging Face (models, tokens never stored)
export HUGGINGFACE_HUB_CACHE="$SANDBOX/cache/hf/hub"
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$SANDBOX/cache/torch"                 # torch.hub / torchvision / lpips weights
export TORCH_EXTENSIONS_DIR="$SANDBOX/cache/torch_extensions"
export TRITON_CACHE_DIR="$SANDBOX/cache/triton"
export CUDA_CACHE_PATH="$SANDBOX/cache/nv"               # CUDA JIT cache (default ~/.nv)
export PIP_CACHE_DIR="$SANDBOX/cache/pip"
export UV_CACHE_DIR="$SANDBOX/cache/uv"
export UV_PYTHON_INSTALL_DIR="$SANDBOX/python"           # standalone Python downloaded by uv
export UV_TOOL_DIR="$SANDBOX/cache/uv_tools"
export XDG_CACHE_HOME="$SANDBOX/cache/xdg"
export XDG_DATA_HOME="$SANDBOX/cache/xdg_data"
export XDG_CONFIG_HOME="$SANDBOX/cache/xdg_config"      # e.g. wandb/matplotlib config
export MPLCONFIGDIR="$SANDBOX/cache/matplotlib"
export WANDB_MODE=disabled                               # requirements pull in wandb: never log online
export WANDB_DIR="$SANDBOX/cache/wandb"
export TMPDIR="$SANDBOX/tmp"                             # Python tempfile, torch inductor, pip builds
export PYTHONNOUSERSITE=1                                # ignore ~/.local site-packages

VENV="$SANDBOX/venv"
REPO_DIR="$SANDBOX/Difix3D"
LOGS="$SANDBOX/logs"
MANIFEST="$SANDBOX/manifest.txt"

# manifest_add TYPE WHAT NOTE  ->  one line per created file/folder/process (rule 2).
manifest_add() {
    printf '%s | %-7s | %s | %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1" "$2" "$3" >> "$MANIFEST"
}
