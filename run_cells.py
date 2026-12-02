import sys, time, matplotlib
matplotlib.use("Agg")
ns = {"__name__": "__main__"}
for f in sys.argv[1:]:
    t = time.time()
    src = open(f, encoding="utf-8").read()
    exec(compile(src, f, "exec"), ns)
    print(f"[{f}] done in {time.time()-t:.1f}s", flush=True)
