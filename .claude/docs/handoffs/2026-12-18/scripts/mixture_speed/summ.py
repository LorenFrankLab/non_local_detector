import json, sys, collections, glob, os
for d in sys.argv[1:]:
    row = json.load(open(glob.glob(d + "/instrumented-r0.json")[0]))
    print("==", row["case"], row["exit_status"], row["error"] or "")
    for s in row["steps"]:
        if s["seconds"] > 0.3 and s["name"].count("/") <= 3:
            print(f"   {s['name']:50s} {s['seconds']:7.1f} s  compile {s['compile_seconds']:6.1f} s ({s['compile_count']})")
    p = d + "/compiles.json"
    if os.path.exists(p):
        ev = json.load(open(p)); sec = collections.Counter(); n = collections.Counter()
        for t, name, s in ev:
            sec[name] += s; n[name] += 1
        print(f"   total compiles {len(ev)}, {sum(sec.values()):.1f} s; top:")
        for name, s in sec.most_common(int(os.environ.get("TOP", 18))):
            print(f"      {s:6.2f} s  {n[name]:4d}x  {name}")
