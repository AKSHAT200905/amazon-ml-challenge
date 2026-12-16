"""Insert text into docs/HANDOFF.md right before an anchor line; FAILS LOUDLY if the anchor is missing
(27 Sep: str.replace on a missing anchor silently dropped ~8 h of HANDOFF updates).
  python scripts/handoff_add.py "<anchor>" <file-with-text>"""
import sys
p = "docs/HANDOFF.md"; anchor = sys.argv[1]; text = open(sys.argv[2]).read()
s = open(p).read()
if anchor not in s:
    sys.exit(f"ANCHOR NOT FOUND in HANDOFF: {anchor!r}")
s = s.replace(anchor, text.rstrip("\n") + "\n\n" + anchor, 1)
open(p, "w").write(s); print(f"HANDOFF updated before {anchor!r} (+{len(text)} chars)")
