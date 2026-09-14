"""Every `--flag` the README passes to a script must exist in that script.

This is the check that caught --celltype_vocab_file, a flag that does not
exist, in the first draft. A README that documents a flag the CLI rejects is
worse than no README: the reader assumes their environment is broken.
"""
import re, subprocess, sys

src = open("README.md", encoding="utf-8").read()
blocks = re.findall(r"```bash\n(.*?)```", src, re.S)
fail = 0
for b in blocks:
    # join shell line continuations so a multi-line invocation reads as one
    cmd = re.sub(r"\\\n\s*", " ", b)
    for line in cmd.split("\n"):
        m = re.search(r"scripts/([\w]+)\.py(.*)", line)
        if not m:
            continue
        script, rest = m.group(1), m.group(2)
        try:
            code = subprocess.check_output(
                ["git", "show", "HEAD:scripts/%s.py" % script], text=True)
        except subprocess.CalledProcessError:
            print("MISSING SCRIPT  scripts/%s.py" % script); fail += 1; continue
        have = set(re.findall(r"add_argument\(\s*[\"'](--[\w-]+)[\"']", code))
        used = set(re.findall(r"(--[\w-]+)", rest))
        bad = sorted(used - have)
        if bad:
            print("BAD FLAGS  scripts/%s.py  %s" % (script, " ".join(bad))); fail += 1
        else:
            print("ok         scripts/%s.py  (%d flags)" % (script, len(used)))
sys.exit(1 if fail else 0)
