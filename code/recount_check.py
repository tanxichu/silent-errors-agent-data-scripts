# Checks the recount against the outcome classes.
# Parameters are set at the top of the file; paths are relative to the repository root.
F = "data/runs/recount_rows_v0.jsonl"
import json
from collections import Counter
R = [json.loads(l) for l in open(F)]
print(len(R), Counter((r['class'], r.get('saved'), r['crash']) for r in R))
ok = [r for r in R if r['class'] == 'correct' and not r['crash']]
print('判对的里有错行的', sum((r['rows_bad'] or 0) > 0 for r in ok), '空值对不上的', sum((r['rows_null_mismatch'] or 0) > 0 for r in ok))
for r in ok:
    if (r['rows_bad'] or 0) > 0: print(' ', r['file'][-75:], r['rows_bad'], r['rows_union'], r['rows_null_mismatch'])
sw = [r for r in R if r['class'] == 'silent_wrong' and not r['crash']]
print('静默错里一行都不错的', sum(r['rows_bad'] == 0 for r in sw), '格子数 ≠ 行数的', sum((r['n_bad_keys'] + r['n_bad_vals']) != r['rows_bad'] for r in sw))
for n, x in (('按行', sorted(r['rows_bad'] / r['rows_union'] for r in sw)), ('按格子（旧）', sorted(r['old_bad_frac'] for r in sw))):
    print(n, len(x), '四分位', x[len(x) // 4], x[len(x) // 2], x[3 * len(x) // 4], '过半', sum(a > .5 for a in x) / len(x), '<10%', sum(a < .1 for a in x) / len(x), '最大', max(x))
