# Summary of edit bench logs (ab.sh): per control the median over rounds of
# frame p95 / max (frame = max of CPU and GPU time) and GPU p95, for A and B.
import re, statistics, sys, glob, os, collections

data = collections.defaultdict(lambda: collections.defaultdict(list))
order = []
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.log"))):
    side = os.path.basename(path).split("-")[0]
    for line in open(path, errors="replace"):
        if not line.startswith("bench "):
            continue
        f = line.split()
        name = f[1]
        nums = re.findall(r"-?\d+\.\d+", line.split("|")[0])
        # frame p50 p95 max, cpu p50 p95 max, gpu p50 p95 max
        v = [float(x) for x in nums[:9]]
        over = int(re.search(r">8ms (\d+)", line).group(1))
        n = int(f[3])
        data[name][side].append(v + [over, n])
        if name not in order:
            order.append(name)

def med(rows, i):
    return statistics.median(r[i] for r in rows) if rows else float("nan")

print(f"{'control':24} {'A p95':>7} {'A max':>7} {'A gpu95':>7} {'A >8':>5}   {'B p95':>7} {'B max':>7} {'B gpu95':>7} {'B >8':>5}")
for name in order:
    a, b = data[name]["a"], data[name]["b"]
    def cols(rows):
        if not rows:
            return f"{'-':>7} {'-':>7} {'-':>7} {'-':>5}"
        return f"{med(rows,1):7.2f} {med(rows,2):7.2f} {med(rows,7):7.2f} {med(rows,9):5.0f}"
    print(f"{name:24} {cols(a)}   {cols(b)}")
