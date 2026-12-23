import argparse
import glob
import os

import h5py
import numpy as np
import openslide
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from bayespath.data import TASKS
from bayespath.encoder import Encoder

FIELD_SIZE = 4096
GRID = 4                                     # sub-fields per side of a field
SUB_SIZE = FIELD_SIZE // GRID
THUMBNAIL_SIZE = 1000


class Fields(Dataset):
    def __init__(self, slides, patch_root, transform):
        self.items = [(name, path, x, y) for name, path, field_xy in slides for x, y in field_xy.tolist()]
        self.patch_root, self.transform = patch_root, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, slide_path, x, y = self.items[i]
        path = os.path.join(self.patch_root, name, f"{x}_{y}.jpg")
        if not os.path.exists(path):
            with openslide.OpenSlide(slide_path) as slide:
                slide.read_region((x, y), 0, (FIELD_SIZE, FIELD_SIZE)).convert("RGB").save(path + ".tmp", "JPEG")
            os.replace(path + ".tmp", path)
        field = Image.open(path).convert("RGB")
        offsets = [(gx * SUB_SIZE, gy * SUB_SIZE) for gy in range(GRID) for gx in range(GRID)]
        subs = [field.crop((dx, dy, dx + SUB_SIZE, dy + SUB_SIZE)) for dx, dy in offsets]
        tissue = [(np.asarray(s.convert("HSV"))[..., 1] > 8).mean() for s in subs]
        pixels = torch.stack([self.transform(image) for image in [field] + subs])
        return pixels, np.array(offsets) + (x, y), np.array(tissue)


def save_thumbnail(slide_path, path):
    if not os.path.exists(path):
        with openslide.OpenSlide(slide_path) as slide:
            slide.get_thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE)).convert("RGB").save(path)


def load_coords(path):
    with h5py.File(path) as f:
        return np.array(sorted(f["coords"][:].tolist(), key=lambda xy: f"{xy[0]}_{xy[1]}.jpg"))


def main():
    p = argparse.ArgumentParser(description="Extract the thumbnail, fields and CONCH features of every slide.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--slide_dir", required=True, help="slides of the task (.svs or .tiff)")
    p.add_argument("--coord_dir", required=True, help="CLAM coordinates of the task (.h5)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--encoder", default="hf_hub:MahmoodLab/conch")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    root = os.path.join(args.data_dir, args.task)
    for name in ("thumbnails", "patches", "features"):
        os.makedirs(os.path.join(root, name), exist_ok=True)

    slides = []
    for slide_path in sorted(glob.glob(os.path.join(args.slide_dir, "*"))):
        name = os.path.basename(slide_path).split(".")[0]
        coord_path = os.path.join(args.coord_dir, f"{name}.h5")
        if os.path.exists(os.path.join(root, "features", f"{name}.npz")):
            continue
        if not os.path.exists(coord_path):
            print(f"{name}: skipped, CLAM found no tissue field")
            continue
        os.makedirs(os.path.join(root, "patches", name), exist_ok=True)
        slides.append((name, slide_path, load_coords(coord_path)))

    encoder = Encoder(args.encoder, device="cuda" if torch.cuda.is_available() else "cpu")
    fields = Fields(slides, os.path.join(root, "patches"), encoder.preprocess)
    loader = iter(DataLoader(fields, batch_size=None, num_workers=args.workers))
    for name, slide_path, field_xy in tqdm(slides, desc=args.task):
        save_thumbnail(slide_path, os.path.join(root, "thumbnails", f"{name}.jpg"))
        emb, sub_xy, tissue = [], [], []
        for _ in field_xy:
            pixels, xy, t = next(loader)
            emb.append(encoder.encode_image(pixels))
            sub_xy.append(xy)
            tissue.append(t)
        emb = np.stack(emb)
        path = os.path.join(root, "features", name)
        np.savez(path + ".tmp.npz", field_xy=field_xy, field_emb=emb[:, 0],
                 sub_xy=np.concatenate(sub_xy), sub_emb=np.concatenate(emb[:, 1:]).astype(np.float16),
                 sub_parent=np.repeat(np.arange(len(field_xy)), GRID * GRID), sub_tissue=np.concatenate(tissue),
                 sub_size=SUB_SIZE)
        os.replace(path + ".tmp.npz", path + ".npz")


if __name__ == "__main__":
    main()
