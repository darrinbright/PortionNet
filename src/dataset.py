import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms

try:
    import open3d as o3d
except ImportError:
    o3d = None


class FoodRGBPointCloud(Dataset):
    def __init__(self, root_dir, excel_path, transform_rgb=None,
                 use_pointcloud=True, pointcloud_root=None, seed=7):
        self.root_dir = Path(root_dir)
        self.transform_rgb = transform_rgb
        self.use_pointcloud = use_pointcloud
        self.seed = seed

        if use_pointcloud and (pointcloud_root is None or o3d is None):
            raise ValueError(
                "Multimodal loading requires pointcloud_root and open3d."
            )

        df = pd.read_excel(excel_path)
        df.columns = df.columns.str.strip()
        self.metadata = {}

        aliases = {
            ("Carrot", "carrrot_8"): ("Carrot", "carrot_8")
        }

        for _, row in df.iterrows():
            key = (
                str(row["Object_name"]).strip(),
                str(row["Food_Type"]).strip()
            )
            key = aliases.get(key, key)

            if key in self.metadata:
                raise ValueError(f"Duplicate nutrition record: {key}")

            self.metadata[key] = np.array(
                [row["Volume"], row["Energy (Kcal)"]],
                dtype=np.float32
            )

        self.classes = sorted(
            p.name for p in self.root_dir.iterdir() if p.is_dir()
        )
        self.class_to_idx = {
            name: i for i, name in enumerate(self.classes)
        }

        self.samples = []
        self.relative_paths = []

        for category in self.classes:
            category_dir = self.root_dir / category
            originals = sorted(
                p for p in category_dir.rglob("Original")
                if p.is_dir()
            )

            for original in originals:
                object_id = original.relative_to(category_dir).parts[0]
                key = (category, object_id)

                if key not in self.metadata:
                    raise ValueError(f"Missing nutrition record: {key}")

                target = self.metadata[key]
                if not np.isfinite(target).all() or (target < 0).any():
                    raise ValueError(
                        f"Invalid volume/energy for {key}: {target}"
                    )

                ply_path = None
                if use_pointcloud:
                    folder = Path(pointcloud_root) / category / object_id
                    matches = sorted(folder.glob("*.ply"))

                    if len(matches) != 1:
                        raise ValueError(
                            f"Expected one PLY in {folder}, "
                            f"found {len(matches)}"
                        )

                    ply_path = matches[0]

                for path in sorted(original.iterdir()):
                    if (
                        path.is_file()
                        and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
                    ):
                        self.samples.append((
                            path,
                            self.class_to_idx[category],
                            key,
                            ply_path
                        ))
                        self.relative_paths.append(
                            path.relative_to(self.root_dir).as_posix()
                        )

        if not self.samples:
            raise ValueError(
                f"No RGB images found under {self.root_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def load_pointcloud(self, ply_path, key, num_points=1024):
        points = np.asarray(
            o3d.io.read_point_cloud(str(ply_path)).points
        )

        if len(points) == 0 or not np.isfinite(points).all():
            raise ValueError(
                f"Empty or invalid point cloud: {ply_path}"
            )

        points = points - points.mean(axis=0)
        max_dist = np.linalg.norm(points, axis=1).max()
        if max_dist > 0:
            points = points / max_dist

        rng = np.random.default_rng(
            self.seed + zlib.crc32("/".join(key).encode())
        )

        if len(points) > num_points:
            indices = rng.choice(
                len(points), num_points, replace=False
            )
            points = points[indices]
        elif len(points) < num_points:
            repeats = int(np.ceil(num_points / len(points)))
            points = np.tile(points, (repeats, 1))[:num_points]

        return torch.tensor(points, dtype=torch.float32)

    def __getitem__(self, idx):
        path, label, key, ply_path = self.samples[idx]

        with Image.open(path) as image:
            rgb = image.convert("RGB")

        if self.transform_rgb is not None:
            rgb = self.transform_rgb(rgb)

        points = (
            self.load_pointcloud(ply_path, key)
            if self.use_pointcloud
            else torch.zeros(1024, 3)
        )

        target = torch.tensor(
            np.log1p(self.metadata[key]),
            dtype=torch.float32
        )

        return rgb, points, label, target


def get_transforms(augment=False):
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])


def get_dataloaders(root_dir, excel_path, batch_size=16,
                    num_workers=4, use_pointcloud=True,
                    train_split=0.8, pointcloud_root=None,
                    seed=7, split_file=None):
    dataset = FoodRGBPointCloud(
        root_dir=root_dir,
        excel_path=excel_path,
        transform_rgb=get_transforms(),
        use_pointcloud=use_pointcloud,
        pointcloud_root=pointcloud_root,
        seed=seed
    )

    split_path = Path(split_file) if split_file is not None else None

    if split_path is not None and split_path.is_file():
        split = json.loads(split_path.read_text())

        if split["class_to_idx"] != dataset.class_to_idx:
            raise ValueError(
                "Saved split class mapping differs from this dataset."
            )

        dataset.seed = int(split["seed"])
        train_paths = split["train"]
        val_paths = split["val"]
        all_paths = train_paths + val_paths

        if (
            len(all_paths) != len(set(all_paths))
            or set(all_paths) != set(dataset.relative_paths)
        ):
            raise ValueError(
                "Saved split contains duplicates or differs "
                "from the RGB file list."
            )

        lookup = {
            path: i for i, path in enumerate(dataset.relative_paths)
        }
        train_idx = [lookup[path] for path in train_paths]
        val_idx = [lookup[path] for path in val_paths]

    else:
        labels = [sample[1] for sample in dataset.samples]

        train_idx, val_idx = train_test_split(
            np.arange(len(dataset)),
            test_size=1.0 - train_split,
            stratify=labels,
            random_state=seed
        )

        split = {
            "seed": seed,
            "class_to_idx": dataset.class_to_idx,
            "train": [
                dataset.relative_paths[i] for i in train_idx
            ],
            "val": [
                dataset.relative_paths[i] for i in val_idx
            ],
        }

        if split_path is not None:
            split_path.parent.mkdir(parents=True, exist_ok=True)
            split_path.write_text(
                json.dumps(split, indent=2) + "\n"
            )

    if not len(train_idx) or not len(val_idx):
        raise ValueError(
            "Both train and validation partitions must contain images."
        )

    dataset.split = split
    generator = torch.Generator().manual_seed(dataset.seed)

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        generator=generator
    )

    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
