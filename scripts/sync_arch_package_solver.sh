#!/bin/sh
# Refresh the Arch package's VONE sidecar + ONNX model from the current
# captcha_solver checkout. Run after retraining, then bump pkgrel and rebuild:
#
#   scripts/sync_arch_package_solver.sh
#   (cd ../vpn-gui/packaging/arch-wails && sed -i 's/^pkgrel=.*/pkgrel=N/' PKGBUILD)
#   make -C ../vpn-gui install-arch-wails
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
vpn=${VPNGUI_ROOT:-"$root/../vpn-gui"}
target="$vpn/packaging/arch-wails/vone"
if [ ! -d "$target" ]; then
  echo "set VPNGUI_ROOT to the vpn-gui checkout (missing $target)" >&2
  exit 1
fi
python=${PYTHON:-"$root/.venv/bin/python"}
"$python" -m solver.export_vone \
  --checkpoint "$root/clickcaptcha/models/vone.pth" \
  --out "$target/vone.onnx"
cp "$root/solver/vone_standalone.py" "$target/vone_standalone.py"
echo "updated $target"
echo "bump pkgrel in $vpn/packaging/arch-wails/PKGBUILD, then run: make -C $vpn install-arch-wails"
