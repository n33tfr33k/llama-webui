#!/usr/bin/env bash
# Regenerate webui.patch from a build clone of llama.cpp that carries the
# local changes. Never edit webui.patch by hand — always regenerate it here,
# so BASELINE + webui.patch can never drift apart.
#
# Usage: ./regen-patch.sh [/path/to/llama.cpp-src]
# (default: current directory must be the llama.cpp clone)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
clone="${1:-$PWD}"

commit="$(sed -n 's/^commit=//p' "$here/BASELINE")"
source_path="$(sed -n 's/^source_path=//p' "$here/BASELINE")"

cd "$clone"

# Untracked files only appear in `git diff` after intent-to-add; the upstream
# .gitignore under source_path keeps build junk (node_modules, .svelte-kit) out.
git add -N -- "$source_path"

# Warn (but proceed) when the clone is not at the pinned commit: the diff is
# taken explicitly against $commit, so this only matters if the checkout has
# been moved on purpose.
head_commit="$(git rev-parse HEAD)"
if [ "$head_commit" != "$commit" ]; then
	echo "warning: clone HEAD is ${head_commit:0:9}, BASELINE pins ${commit:0:9}" >&2
	echo "warning: patch will still be generated against BASELINE, but was built/tested elsewhere" >&2
fi

git diff "$commit" -- "$source_path" > "$here/webui.patch"

echo "wrote $here/webui.patch ($(wc -l < "$here/webui.patch") lines, vs ${commit:0:9})"
