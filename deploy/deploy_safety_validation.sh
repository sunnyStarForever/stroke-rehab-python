#!/usr/bin/env bash
set -eu

# Creates a new sibling directory and refuses to overwrite any existing path.
SOURCE_DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
PARENT_DIR="${2:-$HOME}"
STAMP="$(date +%Y%m%d-%H%M%S)"
TARGET_DIR="$PARENT_DIR/stroke-rehab-safety-validation-$STAMP"

if [ -e "$TARGET_DIR" ]; then
  echo "Refusing to overwrite existing path: $TARGET_DIR" >&2
  exit 2
fi

mkdir "$TARGET_DIR"
cp -a "$SOURCE_DIR" "$TARGET_DIR/python_version"
printf '%s\n' "$TARGET_DIR" > "$TARGET_DIR/VALIDATION_DIRECTORY.txt"
echo "Created isolated validation copy: $TARGET_DIR"
echo "Existing projects were not modified."
