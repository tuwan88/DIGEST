#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STUB_LIB="$ROOT_DIR/third_party/lib/libittnotify_stub.so"

if [[ ! -f "$STUB_LIB" ]]; then
  echo "note: optional stub library not built yet ($STUB_LIB); run 'bash scripts/build_ittnotify_stub.sh' if needed." >&2
fi

source "$ROOT_DIR/scripts/activate_runtime.sh"

python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'available:', torch.cuda.is_available())"
python -c "import torch_geometric; print('torch_geometric:', torch_geometric.__version__)"
python -c "import torch_scatter, torch_sparse; print('pyg ops ok')"
