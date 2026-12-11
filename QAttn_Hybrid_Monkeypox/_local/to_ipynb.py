import json, sys, re
src, dst = sys.argv[1], sys.argv[2]
cells, cur, kind = [], [], None
def flush():
    if kind is None: return
    while cur and not cur[-1].strip(): cur.pop()
    while cur and not cur[0].strip(): cur.pop(0)
    lines = [re.sub(r"^# ?", "", l) for l in cur] if kind == "markdown" else cur
    src_ = [l + "\n" for l in lines][:-1] + lines[-1:]
    c = {"cell_type": kind, "metadata": {}, "source": src_}
    if kind == "code": c.update(execution_count=None, outputs=[])
    cells.append(c)
for line in open(src).read().split("\n"):
    if line.startswith("# %%"):
        flush(); cur = []; kind = "markdown" if "[markdown]" in line else "code"; continue
    cur.append(line)
flush()
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(dst, "w"), indent=1); print(len(cells), "cells written")
