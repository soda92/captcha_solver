#!/bin/sh
# 从当前的 captcha_solver 检出目录刷新 Arch 包中的 VONE sidecar 和 ONNX 模型。
# 重新训练后运行，然后递增 pkgrel 并重新构建：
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
