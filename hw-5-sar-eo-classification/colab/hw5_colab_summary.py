"""Mean, standard deviation and paired t-tests of the five-seed Colab runs.

Reads the result lines of hw5_colab_log.txt ("name: best epoch E, validation
V%, test T% ..."). A paired t-test over seeds compares two configurations
trained with the same seeds; with five seeds it has 4 degrees of freedom.
"""
import re
import sys
from collections import defaultdict

from scipy import stats

LOG = sys.argv[1] if len(sys.argv) > 1 else "hw5_colab_log.txt"
pat = re.compile(r"^(\w[\w.]*)_s(\d): best epoch (\d+), validation ([\d.]+)%, test ([\d.]+)%")
test, val = defaultdict(dict), defaultdict(dict)
for line in open(LOG):
    m = pat.match(line.strip())
    if m:
        stem, seed = m.group(1), int(m.group(2))
        val[stem][seed] = float(m.group(4))
        test[stem][seed] = float(m.group(5))


def ms(d):
    x = [d[s] for s in sorted(d)]
    mean = sum(x) / len(x)
    sd = (sum((v - mean) ** 2 for v in x) / (len(x) - 1)) ** 0.5 if len(x) > 1 else 0.0
    return mean, sd, x


print(f"{'configuration':28s} {'n':>2s}  {'test mean ± SD':>15s}  {'validation':>15s}  test by seed")
for stem in test:
    m, s, x = ms(test[stem])
    vm, vs, _ = ms(val[stem])
    print(f"{stem:28s} {len(x):2d}  {m:7.1f} ± {s:4.1f}  {vm:7.1f} ± {vs:4.1f}  {x}")


def paired(a, b):
    seeds = sorted(set(test[a]) & set(test[b]))
    x = [test[a][s] for s in seeds]
    y = [test[b][s] for s in seeds]
    t, p = stats.ttest_rel(x, y)
    d = sum(u - v for u, v in zip(x, y)) / len(x)
    print(f"{a} vs {b} (seeds {seeds}): {sum(x) / len(x):.1f} vs {sum(y) / len(y):.1f}, "
          f"mean difference {d:+.1f}, paired t p = {p:.3g}")


print()
for a, b in [("q1_both", "q1_sar"), ("q1_both", "q1_eo"), ("q1_eo", "q1_sar"), ("q1_both_track", "q1_both"),
             ("q1_both_natural", "q1_both"), ("q1_both_purged", "q1_both"), ("q1_sar_from_eo", "q1_sar"),
             ("q3_pk", "q1_both"), ("q3_split_L2", "q3_pk"), ("q3_split_L4", "q3_pk"), ("q3_split_L8", "q3_pk"),
             ("q3_split_L4", "q3_split_L4random"), ("q3_triplet_L4_w0.5_m0.2", "q3_split_L4"),
             ("q3_triplet_L4_w0.5_m0.5", "q3_split_L4"), ("q3_triplet_L4_w1_m0.2", "q3_split_L4"),
             ("q3_triplet_L4_w1_m0.5", "q3_split_L4"), ("q3_triplet_class", "q3_split_L4"),
             ("q3_pk_triplet", "q3_pk"), ("q3_triplet_L4_w1_m0.5", "q3_pk")]:
    if a in test and b in test:
        paired(a, b)
