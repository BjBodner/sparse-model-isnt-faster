"""
09a_prepare_gtsrb.py -- turn the official GTSRB archives into one small .npz.

Reads the PPM images straight out of the zips (no extraction), resizes each full
image (sign plus its ~10% border) to 32x32, and keeps the track id of every training
image: GTSRB records each physical sign as a track of ~30 near-identical frames, so
any validation split must be made by track, never by image.

Inputs (official files, the ones torchvision downloads; MD5s checked):
  GTSRB-Training_fixed.zip      513f3c79a4c5141765e10e952eaa2478   26,640 images, 43 classes
  GTSRB_Final_Test_Images.zip   c7e4e6327067d32654124b0fe9e82185   12,630 images
  GTSRB_Final_Test_GT.zip       fe31e9c9270bbcd7b84b7f21a9d9d9e5   test labels
Source: https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/
Dataset: J. Stallkamp, M. Schlipsing, J. Salmen and C. Igel (2012), Neural Networks 32.

Usage: python code/09a_prepare_gtsrb.py <folder with the 3 zips>   -> <folder>/gtsrb32.npz
"""
import csv
import hashlib
import io
import os
import sys
import zipfile

import numpy as np
from PIL import Image

folder = sys.argv[1]
MD5 = {"GTSRB-Training_fixed.zip": "513f3c79a4c5141765e10e952eaa2478",
       "GTSRB_Final_Test_Images.zip": "c7e4e6327067d32654124b0fe9e82185",
       "GTSRB_Final_Test_GT.zip": "fe31e9c9270bbcd7b84b7f21a9d9d9e5"}
for name, want in MD5.items():
    h = hashlib.md5(open(os.path.join(folder, name), "rb").read()).hexdigest()
    assert h == want, f"{name}: md5 {h} != {want}"
SIZE = 32


def load(zf, path):
    with Image.open(io.BytesIO(zf.read(path))) as im:
        return np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR), dtype=np.uint8)


tr = zipfile.ZipFile(os.path.join(folder, "GTSRB-Training_fixed.zip"))
xs, ys, tracks = [], [], []
for c in range(43):
    base = f"GTSRB/Training/{c:05d}/"
    rows = list(csv.DictReader(io.StringIO(tr.read(base + f"GT-{c:05d}.csv").decode()), delimiter=";"))
    for r in rows:
        xs.append(load(tr, base + r["Filename"]))
        ys.append(int(r["ClassId"]))
        tracks.append(c * 1000 + int(r["Filename"].split("_")[0]))    # unique per class+track
x_train, y_train, track_train = np.stack(xs), np.array(ys), np.array(tracks)

te = zipfile.ZipFile(os.path.join(folder, "GTSRB_Final_Test_Images.zip"))
gt = zipfile.ZipFile(os.path.join(folder, "GTSRB_Final_Test_GT.zip"))
rows = list(csv.DictReader(io.StringIO(gt.read("GT-final_test.csv").decode()), delimiter=";"))
x_test = np.stack([load(te, "GTSRB/Final_Test/Images/" + r["Filename"]) for r in rows])
y_test = np.array([int(r["ClassId"]) for r in rows])

counts = np.bincount(y_train, minlength=43)
print(f"train {x_train.shape} ({len(np.unique(track_train))} tracks), test {x_test.shape}, "
      f"43 classes, images per class {counts.min()} to {counts.max()}")
np.savez_compressed(os.path.join(folder, "gtsrb32.npz"), x_train=x_train, y_train=y_train,
                    track_train=track_train, x_test=x_test, y_test=y_test)
print("wrote", os.path.join(folder, "gtsrb32.npz"))
