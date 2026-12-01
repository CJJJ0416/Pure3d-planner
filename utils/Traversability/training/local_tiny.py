"""Reproducible local setup and acceptance for the moving-window Tiny model."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess

from utils.Traversability.data.rolling_window import CORE_SIZE, HALO, MODE
from utils.pointcloud import ROOT, read_json, workspace_path, write_json


TINY_SHA256 = "e49a1944403d4ec3df459537fb7d5b132326736d0ebdb7c5a74868f3fa50d137"
FIXED_SEEDS = {"val": 2026120101, "test": 2026120102}


def init(path):
    config = read_json(ROOT / "utils/Traversability/training/configs/full3d_small_frozen.json")
    run = path.parent.name
    weight_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    weights = weight_root / "hub/models--Pointcept--Utonia/blobs" / TINY_SHA256
    if not weights.is_file():
        raise FileNotFoundError(f"Official Tiny weights not found at {weights}")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TINY_SHA256:
            raise ValueError("Official Tiny SHA256 mismatch")
    config.update(
        architecture="full3d_tiny_rolling_3cond_v1",
        seed=2026120100,
        output=str(path.parent.resolve()),
        data=f"datasets/{run}",
        fixed_data=f"datasets/{run}/fixed_source/prepared",
        batch_size=1,
        accumulation_steps=2,
        encoder_learning_rate=1e-5,
        encoder_minimum_learning_rate=1e-7,
    )
    config["window"] = dict(mode=MODE, core_size_m=list(CORE_SIZE), context_m=HALO)
    config["rotation"]["seed_start"] = 2026120110
    config["encoder"].update(
        name="utonia_tiny", weights=str(weights), sha256=TINY_SHA256, feature_channels=486, frozen=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and read_json(path) != config:
        raise ValueError("Configuration already exists with different settings")
    if not path.exists():
        write_json(path, config)


def prepare_fixed_data(config):
    """Produce fixed, disjoint WFC geometry and native three-condition labels."""
    import trimesh
    from common.pointcloud_io import write_pcd
    from utils.mesh_sampling import sample_surface
    from utils.Traversability.data.sliced import prepare

    prepared = workspace_path(config["fixed_data"])
    parent = prepared.parent
    source = parent / "source"
    source.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, seed in FIXED_SEEDS.items():
        scene = f"scene_{seed}"
        folder = source / scene
        folder.mkdir(exist_ok=True)
        if not (folder / "geometry_ready.json").exists():
            with (folder / "generation.log").open("a") as log:
                subprocess.run(
                    [
                        config["generator_python"], "-u",
                        str(ROOT / "Simulator/geneator/generate_wfc_multifloor.py"),
                        "--config", str(workspace_path(config["generator_config"])),
                        "--seed", str(seed), "--output", str(folder),
                        "--cache-dir", str(parent / "wfc_cache"),
                    ],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                )
            write_json(folder / "geometry_ready.json", dict(seed=seed))
        if not (folder / "sampling_ready.json").exists():
            mesh = trimesh.load_mesh(folder / "terrain.obj", process=False)
            points, report = sample_surface(mesh, config["rotation"]["surface_spacing_m"])
            write_pcd(folder / "terrain.pcd", points)
            write_json(folder / "sampling_ready.json", report)
        rows.append(dict(id=scene, folder=scene, split=split, seed=seed))
        print(f"FIXED GEOMETRY READY {split} {seed}", flush=True)
    write_json(source / "manifest.json", dict(scenes=rows))
    prepare(dict(config, source_data=str(source), data=str(prepared)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("init", "prepare", "verify"))
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    if args.stage == "init":
        init(args.config)
    elif args.stage == "prepare":
        prepare_fixed_data(read_json(args.config))
    else:
        from utils.Traversability.training.local_tiny_verify import verify

        verify(read_json(args.config))


if __name__ == "__main__":
    main()
