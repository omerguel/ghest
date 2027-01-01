#!/usr/bin/env bash
# A/B edit bench: runs the scripts of gen.py with two app builds in turn
# (A B A B ...) on the same load, then prints the median of each number over
# the rounds per control (summary.py).
#
#   tools/edit_bench/ab.sh A_DIR B_DIR PHOTO ROUNDS GROUP...
#
# A_DIR / B_DIR hold a ghest binary and its assets. PHOTO is opened in
# Develop; the catalog lives in $ROOT (default /tmp/ghest_bench/root). EXTRA
# adds app arguments (e.g. "--size 1440x932 --dpi 2").
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
a="$1" b="$2" photo="$3" rounds="$4"
shift 4
export OUT="${OUT:-/tmp/ghest_bench}"
root="${ROOT:-$OUT/root}"
python3 "$here/gen.py" "$@"
logs="$OUT/logs"
mkdir -p "$logs"
rm -f "$logs"/*.log
for r in $(seq 1 "$rounds"); do
	for g in "$@"; do
		for side in a b; do
			dir="$a"
			[[ $side == b ]] && dir="$b"
			GHEST_PACE="${GHEST_PACE:-120}" "$dir/ghest" --root "$root" --open "$photo" --module develop \
				--script "$OUT/$g.txt" ${EXTRA:-} > "$logs/$side-$g-$r.log" 2>&1 || true
		done
	done
done
python3 "$here/summary.py" "$logs"
