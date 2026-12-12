import xml.etree.ElementTree as ET
import random, shutil, os, glob

CL = {"with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 2}
xmls = sorted(glob.glob("data/raw/annotations/*.xml"))
random.seed(42)
random.shuffle(xmls)
n = len(xmls)
parts = {"train": xmls[:int(.7*n)],
         "val":   xmls[int(.7*n):int(.9*n)],
         "test":  xmls[int(.9*n):]}

for s, lst in parts.items():
    os.makedirs(f"data/mask/images/{s}", exist_ok=True)
    os.makedirs(f"data/mask/labels/{s}", exist_ok=True)
    for x in lst:
        r = ET.parse(x).getroot()
        name = r.find("filename").text
        W = int(r.find("size/width").text)
        H = int(r.find("size/height").text)
        lines = []
        for o in r.findall("object"):
            c = CL[o.find("name").text]
            b = o.find("bndbox")
            x1, y1, x2, y2 = [int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")]
            lines.append(f"{c} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        shutil.copy(f"data/raw/images/{name}", f"data/mask/images/{s}/{name}")
        with open(f"data/mask/labels/{s}/{os.path.splitext(name)[0]}.txt", "w") as f:
            f.write("\n".join(lines))
    print(s, ":", len(lst), "images")