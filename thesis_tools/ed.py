"""Small helpers for exact edits in the thesis .tex files."""
import sys
def ed(p, o, n, cnt=1):
    s = open(p).read()
    assert s.count(o) == cnt, (p, o[:80], s.count(o))
    open(p, 'w').write(s.replace(o, n))
def rep(p, start, end, new, keep_end=True):
    s = open(p).read(); i = s.index(start); j = s.index(end, i + len(start))
    open(p, 'w').write(s[:i] + new + (s[j:] if keep_end else s[j + len(end):]))
