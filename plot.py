#!/home/wjmolina/Documents/github/alphazero/.venv/bin/python
import csv
import subprocess

import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("out/log.csv")))
fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
a.plot([float(r["ploss"]) for r in rows])
a.set_ylabel("policy loss")
a.grid(True)
b.plot([float(r["vloss"]) for r in rows])
b.set_ylabel("value loss")
b.grid(True)
b.set_xlabel("checkpoint (10s intervals)")
plt.tight_layout()
plt.savefig("out/progress.png")
print("saved out/progress.png")
subprocess.Popen(["xdg-open", "out/progress.png"])
