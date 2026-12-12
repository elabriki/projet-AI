import glob
noms = ["with_mask", "without_mask", "mask_weared_incorrect"]
for s in ["train", "val", "test"]:
    n = [0, 0, 0]
    for f in glob.glob(f"data/mask/labels/{s}/*.txt"):
        for l in open(f):
            if l.strip():
                n[int(l.split()[0])] += 1
    print(s, dict(zip(noms, n)))