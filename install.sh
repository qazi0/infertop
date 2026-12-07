#!/bin/sh
# Install infertop pre-built binary for macOS or Linux.
# Usage: curl -fsSL https://raw.githubusercontent.com/qazi0/infertop/main/install.sh | sh

set -eu

REPO="qazi0/infertop"
INSTALL_DIR="${INFERTOP_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${INFERTOP_VERSION:-latest}"

OS=$(uname -s)
ARCH=$(uname -m)

case "$OS" in
  Darwin)
    case "$ARCH" in
      arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
      x86_64)        TARGET="x86_64-apple-darwin" ;;
      *)
        echo "infertop: unsupported macOS architecture: $ARCH" >&2
        exit 1
        ;;
    esac
    ;;
  Linux)
    case "$ARCH" in
      x86_64|amd64)  TARGET="x86_64-unknown-linux-musl" ;;
      aarch64|arm64) TARGET="aarch64-unknown-linux-musl" ;;
      *)
        echo "infertop: unsupported Linux architecture: $ARCH" >&2
        exit 1
        ;;
    esac
    ;;
  *)
    echo "infertop: unsupported OS: $OS (macOS and Linux are supported)" >&2
    exit 1
    ;;
esac

ARCHIVE="infertop-${TARGET}.tar.gz"
if [ "$VERSION" = "latest" ]; then
  URL="https://github.com/${REPO}/releases/latest/download/${ARCHIVE}"
else
  URL="https://github.com/${REPO}/releases/download/${VERSION}/${ARCHIVE}"
fi

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

echo "Downloading ${ARCHIVE} (${VERSION})..."
if command -v curl >/dev/null 2>&1; then
  curl -fsSL "$URL" -o "${TMP_DIR}/${ARCHIVE}"
elif command -v wget >/dev/null 2>&1; then
  wget -qO "${TMP_DIR}/${ARCHIVE}" "$URL"
else
  echo "infertop: curl or wget is required" >&2
  exit 1
fi

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"
mkdir -p "$INSTALL_DIR"
# Atomic replace keeps macOS Apple Silicon code-signature cache happy
cp "${TMP_DIR}/infertop" "${INSTALL_DIR}/infertop.new"
chmod 755 "${INSTALL_DIR}/infertop.new"
mv "${INSTALL_DIR}/infertop.new" "${INSTALL_DIR}/infertop"

echo "Installed infertop to ${INSTALL_DIR}/infertop"
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    ;;
esac
