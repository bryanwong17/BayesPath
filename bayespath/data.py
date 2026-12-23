import ast
import json
import os
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

CLASSIFICATION = ("tcga", "gtex", "panda")
VQA = ("tcga_expert_vqa", "tcga_slidebench")
TASKS = CLASSIFICATION + VQA

IMAGE_SIZE = 1024
MIN_TISSUE = 0.5


@dataclass
class Question:
    task: str
    slide: str
    text: str
    choices: list
    answer: str

    @property
    def is_classification(self):
        return self.task in CLASSIFICATION

    @property
    def id(self):
        return f"{self.slide}_{zlib.crc32(self.text.encode()):08x}"


def load_questions(csv_path, task):
    df = pd.read_csv(csv_path)
    questions = []
    for _, row in df[df["benchmark_name"] == task].iterrows():
        choices = [str(c) for c in ast.literal_eval(row["options"])]
        answer = str(row["answer"])
        # Answers are 1-based option indices, except for PANDA, where they are the ISUP grade itself.
        if task != "panda" and answer.isdigit():
            answer = choices[int(answer) - 1]
        questions.append(Question(task, str(row["image_path"]).split(".")[0], row["prompt"], choices, answer))
    return questions


def fold_of(slide):
    return zlib.crc32(slide.encode()) % 2


def load_stats(stats_dir, task):
    with open(os.path.join(stats_dir, f"{task}.json")) as f:
        stats = json.load(f)
    return stats["choices"], {int(k): {n: np.array(v) for n, v in s.items()} for k, s in stats["folds"].items()}


def l2_normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


class Slide:
    def __init__(self, data_dir, task, name):
        root = os.path.join(data_dir, task)
        self.thumbnail_path = os.path.join(root, "thumbnails", f"{name}.jpg")
        self.patch_dir = os.path.join(root, "patches", name)
        with np.load(os.path.join(root, "features", f"{name}.npz")) as z:
            keep = z["sub_tissue"] >= MIN_TISSUE
            self.field_xy = z["field_xy"]
            self.sub_xy = z["sub_xy"][keep]
            self.sub_size = int(z["sub_size"])
            self.parent = z["sub_parent"][keep]
            self.field_emb = l2_normalize(z["field_emb"].astype(np.float32))
            self.sub_emb = l2_normalize(z["sub_emb"][keep].astype(np.float32))
        self.num_fields = len(self.field_xy)

    def thumbnail(self):
        image = Image.open(self.thumbnail_path).convert("RGB")
        image.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
        return image

    def view(self, v):
        field = v if v < self.num_fields else self.parent[v - self.num_fields]
        x0, y0 = (int(c) for c in self.field_xy[field])
        image = Image.open(os.path.join(self.patch_dir, f"{x0}_{y0}.jpg")).convert("RGB")
        coords, magnification = (x0, y0), 5
        if v >= self.num_fields:
            x, y = (int(c) for c in self.sub_xy[v - self.num_fields])
            image = image.crop((x - x0, y - y0, x - x0 + self.sub_size, y - y0 + self.sub_size))
            coords, magnification = (x, y), 20
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
        return image, coords, magnification
