#!/usr/bin/env bash
# Install the pinned Tela engine release (sfumato-ai/tela) for Hela3.
# Default: v0.5.26, auto CUDA variant (cu134/cu128), SHA-256 verified.
set -euo pipefail

VERSION="${TELA_VERSION:-v0.5.26}"
INSTALL_DIR="${TELA_INSTALL_DIR:-$HOME/.local}"
REQUESTED_CUDA="${TELA_CUDA:-}"
FORCE=0
DRY_RUN=0
SKIP_SHA=0
ARCHIVE=""
DOWNLOAD_ONLY=""

usage() {
  cat <<'EOF'
Usage: install_tela.sh [options]
  --cuda cu134|cu128     choose CUDA build (default: auto from nvidia-smi)
  --version vX.Y.Z       Tela version (default: v0.5.26)
  --install-dir DIR      install prefix (default: ~/.local -> DIR/bin/tela)
  --force                reinstall even if the target version is already installed
  --skip-sha             skip SHA-256 verification (not recommended)
  --download-only DIR    download and verify the archive into DIR, do not install
  --archive FILE         install from an archive made by --download-only (no network)
  --dry-run              print what would happen
  -h, --help
Env: TELA_VERSION, TELA_CUDA, TELA_INSTALL_DIR
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --cuda) REQUESTED_CUDA="${2:-}"; shift 2 ;;
    --cuda=*) REQUESTED_CUDA="${1#*=}"; shift ;;
    --version) VERSION="${2:-}"; shift 2 ;;
    --version=*) VERSION="${1#*=}"; shift ;;
    --install-dir) INSTALL_DIR="${2:-}"; shift 2 ;;
    --install-dir=*) INSTALL_DIR="${1#*=}"; shift ;;
    --force) FORCE=1; shift ;;
    --skip-sha) SKIP_SHA=1; shift ;;
    --download-only) DOWNLOAD_ONLY="${2:?}"; shift 2 ;;
    --archive) ARCHIVE="${2:?}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install_tela.sh: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

INSTALL_DIR="${INSTALL_DIR%/}"
[ "$INSTALL_DIR" = "/" ] || true
REPO="sfumato-ai/tela"
TARGET="$INSTALL_DIR/bin/tela"

case "$VERSION" in
  v*) TAG="$VERSION" ;;
  *) TAG="v$VERSION" ;;
esac

if [ "$FORCE" -eq 0 ] && [ -z "$DOWNLOAD_ONLY" ] && [ -x "$TARGET" ]; then
  CUR="$("$TARGET" --version 2>/dev/null || true)"
  case "$CUR" in
    *"${TAG#v}"*) echo "Tela $TAG already installed at $TARGET ($CUR)"; exit 0 ;;
  esac
fi

if [ -n "$REQUESTED_CUDA" ]; then
  case "$REQUESTED_CUDA" in
    cu128|cu134) CUDA_VARIANT="$REQUESTED_CUDA" ;;
    *) echo "invalid --cuda '$REQUESTED_CUDA' (expected cu128 or cu134)" >&2; exit 2 ;;
  esac
else
  driver_cuda=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    driver_cuda="$(nvidia-smi 2>/dev/null | sed -nE 's/.*CUDA (UMD )?Version:[[:space:]]*([0-9]+\.[0-9]+).*/\2/p' | head -n1 || true)"
  fi
  if [ -n "$driver_cuda" ] && [ "${driver_cuda%%.*}" -ge 13 ] 2>/dev/null; then
    CUDA_VARIANT="cu134"
  else
    CUDA_VARIANT="cu128"
  fi
fi
ASSET="tela-linux-x86_64-${CUDA_VARIANT}.tar.gz"
URL="https://github.com/$REPO/releases/download/$TAG/$ASSET"
SUMS_URL="https://github.com/$REPO/releases/download/$TAG/SHA256SUMS.txt"

EXPECTED_SHA=""
if [ "$SKIP_SHA" -eq 0 ]; then
  if [ "$TAG" = "v0.5.26" ]; then
    if [ "$CUDA_VARIANT" = "cu134" ]; then
      EXPECTED_SHA="72379e49013b21d967f68a9345c20fce5f6837e4ef264fb8cfe7caaa52f07195"
    else
      EXPECTED_SHA="45df100348c17cee1694fc9aae578643d15cd3c862dc28ba13f40101ecb194cb"
    fi
  elif [ -n "$ARCHIVE" ]; then
    EXPECTED_SHA="$(awk '{print $1; exit}' "$ARCHIVE.sha256" 2>/dev/null || true)"
    [ -n "$EXPECTED_SHA" ] || { echo "$ARCHIVE.sha256 is missing" >&2; exit 1; }
  else
    sums_tmp="$(mktemp)"
    if curl -fsSL --retry 2 --max-time 60 "$SUMS_URL" -o "$sums_tmp" 2>/dev/null; then
      EXPECTED_SHA="$(awk -v f="$ASSET" '$2==f || $2=="*"f {print $1; exit}' "$sums_tmp" || true)"
    fi
    rm -f "$sums_tmp"
    if [ -z "$EXPECTED_SHA" ]; then
      echo "warning: no SHA256SUMS entry found for $ASSET; skipping checksum" >&2
    fi
  fi
fi

echo "Tela $TAG ($CUDA_VARIANT) -> $TARGET"
if [ "$DRY_RUN" -eq 1 ]; then
  echo "would download $URL"
  [ -n "$EXPECTED_SHA" ] && echo "would verify sha256 $EXPECTED_SHA"
  exit 0
fi

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }
command -v tar >/dev/null 2>&1 || { echo "tar is required" >&2; exit 1; }

tmp="$(mktemp -d)"
cleanup() { find "$tmp" -mindepth 1 -depth -delete 2>/dev/null || true; rmdir "$tmp" 2>/dev/null || true; }
trap cleanup EXIT
archive="$tmp/$ASSET"
if [ -n "$ARCHIVE" ]; then
  archive="$ARCHIVE"
elif echo "Downloading $URL ..."; [ -t 2 ]; then
  curl -fL --progress-bar --retry 3 --retry-delay 2 "$URL" -o "$archive"
else
  curl -fsSL --retry 3 --retry-delay 2 "$URL" -o "$archive"
fi

if [ -n "$EXPECTED_SHA" ]; then
  echo "Verifying SHA-256 ..."
  got="$(sha256sum "$archive" | awk '{print $1}')"
  if [ "$got" != "$EXPECTED_SHA" ]; then
    echo "SHA-256 mismatch for $ASSET: expected $EXPECTED_SHA, got $got" >&2
    exit 1
  fi
fi

if [ -n "$DOWNLOAD_ONLY" ]; then
  mkdir -p "$DOWNLOAD_ONLY"
  (cd "$(dirname "$archive")" && sha256sum "$ASSET") > "$DOWNLOAD_ONLY/$ASSET.sha256"
  mv "$archive" "$DOWNLOAD_ONLY/$ASSET"
  exit 0
fi

mkdir -p "$INSTALL_DIR"
if [ -f "$TARGET" ]; then
  backup="$TARGET.bak-$(date +%Y%m%d-%H%M%S)"
  cp -p "$TARGET" "$backup"
  echo "Backed up existing binary to $backup"
fi
tar -xzf "$archive" -C "$INSTALL_DIR"
if [ ! -x "$TARGET" ]; then
  echo "install failed: $TARGET missing after extraction" >&2
  exit 1
fi
"$TARGET" --version || true
echo "Installed Tela $TAG -> $TARGET"
