#!/bin/bash
# Builds Ghest with the newest Blood. For the modes: ./build.sh help
set -euo pipefail
cd "$(dirname "$0")"
if [[ "$*" == "clean all" ]]; then
	rm -rf build .blood
	exit
fi
export PATH="$HOME/.blood/bin:$PATH"
if [[ ! -x "$HOME/.blood/bin/blood" ]]; then
	curl -fsSL https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.sh | sh
else
	# Without a network the installed version builds.
	blood update >/dev/null || echo "blood: no update, the installed version builds" >&2
fi
# The packages of Blood have the version of the compiler.
version=$(blood --version | awk 'NR == 1 { print $2 }')
grep -q "refs/tags/v$version\"" package.lock || blood pkg update
exec blood run build.main -- "$@"
