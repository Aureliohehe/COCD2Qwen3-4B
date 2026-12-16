#!/usr/bin/env bash
set -euo pipefail

src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if ! awk '
  /^[[:space:]]*%/ { next }
  /\\StudentName([^[:alpha:]]|$)/ {
    name_count++
    if ($0 !~ /^[[:space:]]*\\newcommand\{\\StudentName\}\{[[:space:]]*\}[[:space:]]*(%.*)?$/) invalid = 1
  }
  /\\StudentID([^[:alpha:]]|$)/ {
    id_count++
    if ($0 !~ /^[[:space:]]*\\newcommand\{\\StudentID\}\{[[:space:]]*\}[[:space:]]*(%.*)?$/) invalid = 1
  }
  END { exit !(name_count == 1 && id_count == 1 && !invalid) }
' "$src/main.tex"; then
  echo "Public build requires one empty StudentName and StudentID definition in report/main.tex." >&2
  exit 1
fi

if ! "${1:-pandoc}" "$src/slides.md" --to=json 2>/dev/null |
    jq -e '.meta | (has("author") or has("authors")) | not' > /dev/null; then
  echo "Public build requires valid report/slides.md metadata without an author." >&2
  exit 1
fi
