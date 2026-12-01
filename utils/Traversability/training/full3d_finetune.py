"""Online complete-3D cost training with Tiny gradients from the first update."""

from utils.Traversability.data.rotating import archive_root
import argparse
from collections import defaultdict
from copy import deepcopy
import gc
import math
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from common.pointcloud_io import write_pcd
from utils.Traversability.conditions import condition_names
from utils.Traversability.data.full3d import prepare_fixed
from utils.Traversability.data.full3d_online import prepare_maps
from utils.Traversability.data.rotating import fixed_manifest, disk_bytes, generation_seeds
from utils.Traversability.data.rolling_window import CORE_SIZE, HALO, MODE, encode
from utils.Traversability.data.sliced import progress, validate_scene_conditions
from utils.Traversability.models.sliced import SlicedCostHead
from utils.Traversability.training.decoupling import decoupling_loss, scene_result, macro
from utils.Traversability.training.condition_response import response_totals
from utils.Traversability.training.rotating import random_state, restore_random, phase_learning_rate
from utils.Traversability.training.sliced import load_encoder
from utils.Traversability.training.train import save_checkpoint
from utils.pointcloud import ROOT, read_json, write_json, workspace_path


class OnlineBlocks(Dataset):
    """在线读取完整三维块的训练数据集。"""

    def __init__(self, config, split, bank):
        self.root = workspace_path(config["data"])
        self.meta = read_json(self.root / "manifest.json")
        self.scenes = {s["id"]: s for s in self.meta["scenes"]}
        self.rows = [r for r in self.meta["blocks"] if r["split"] == split]
        condition_names(config)
        for name in {row["scene"] for row in self.rows}:
            validate_scene_conditions(self.root / name, self.scenes[name])
        self.bank = bank
        self.arrays = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        name = row["scene"]
        folder = self.root / name
        if name not in self.arrays:
            self.arrays[name] = {
                key: np.load(folder / (key + ".npy"), mmap_mode="r")
                for key in ["geometry_coord", "cost", "conditions", "facility"]
            }
        arrays = self.arrays[name]
        with np.load(folder / "maps" / (row["id"] + ".npz")) as a:
            context = a["context_index"]
            local = a["query_local"].astype(np.int64)
            point_index = a["point_index"].copy()
        banks = self.scenes[name]["banks"]
        columns = banks[self.bank] if self.bank is not None else banks[0] + banks[1]
        return dict(
            coord=torch.from_numpy(np.array(arrays["geometry_coord"][context])),
            query_local=torch.from_numpy(local),
            target=torch.from_numpy(np.array(arrays["cost"][point_index][:, columns], np.float32)),
            conditions=torch.from_numpy(np.array(arrays["conditions"][columns], np.float32)),
            facility=torch.from_numpy(np.array(arrays["facility"][point_index])),
            point_index=point_index,
            scene=name,
            block=row["id"],
            core_lower=row["lower"],
        )


def keep_samples(samples):
    """返回参与当前 batch 的样本列表。"""
    return samples


def loader(data, config, order=None):
    """构建训练/评估 DataLoader。"""
    return DataLoader(
        data,
        batch_size=config["batch_size"],
        sampler=order,
        num_workers=config["num_workers"],
        pin_memory=True,
        collate_fn=keep_samples,
    )


def encode_online(encoder, coord, local, config, core_lower):
    """Gradients cross feature gathers/casts. Integer geometry maps remain fixed."""
    coord = coord.to(config["device"], non_blocking=True)
    local = local.to(config["device"], non_blocking=True)
    return encode(encoder, coord, local, config, core_lower)


def forward_samples(encoder, head, samples, config):
    """对一个 batch 的样本执行编码并缓存特征。"""
    features = []
    inverse = []
    voxel_batch = []
    point_batch = []
    offset = 0
    for i, sample in enumerate(samples):
        feature, back = encode_online(
            encoder, sample["coord"], sample["query_local"], config, sample["core_lower"]
        )
        features.append(feature)
        inverse.append(back + offset)
        voxel_batch.append(torch.full((len(feature),), i, dtype=torch.long, device=config["device"]))
        point_batch.append(torch.full((len(back),), i, dtype=torch.long, device=config["device"]))
        offset += len(feature)
    conditions = torch.stack([s["conditions"] for s in samples]).to(config["device"], non_blocking=True)
    predicted = head(torch.cat(features), conditions, torch.cat(voxel_batch))[torch.cat(inverse)]
    target = torch.cat([s["target"] for s in samples]).to(config["device"], non_blocking=True)
    facility = torch.cat([s["facility"] for s in samples]).to(config["device"], non_blocking=True)
    return predicted, target, facility, torch.cat(point_batch)


@torch.inference_mode()
def evaluate(encoder, head, config, split, export=None, response_path=None):
    """评估指定 split 并导出预测/响应。"""
    encoder.eval()
    head.eval()
    data = OnlineBlocks(config, split, None)
    pairs = next(iter(data.scenes.values()))["pairs"]
    names = condition_names(config)
    records = defaultdict(lambda: dict(absolute=0.0, count=0, response=np.zeros((len(names), 10), np.float64)))
    regional = np.zeros((2, 2), np.float64)
    threshold = np.zeros(4, np.float64)
    predictions = {}
    curves = {}
    for samples in loader(data, config):
        predicted, target, facility, batch = forward_samples(encoder, head, samples, config)
        error = abs(predicted - target)
        for group, mask in enumerate([facility, ~facility]):
            regional[group] += [float(error[mask].sum()), int(mask.sum()) * target.shape[1]]
        limit = 15 / 50
        low = target <= limit
        high = ~low
        threshold += [
            int(((predicted > limit) & low).sum()),
            int(low.sum()),
            int(((predicted <= limit) & high).sum()),
            int(high.sum()),
        ]
        for i, sample in enumerate(samples):
            name = sample["scene"]
            take = batch == i
            rec = records[name]
            rec["absolute"] += float(error[take].sum())
            rec["count"] += int(take.sum()) * target.shape[1]
            offset = 0
            for bank in data.scenes[name]["banks"]:
                columns = slice(offset, offset + len(bank))
                rec["response"] += (
                    response_totals(
                        predicted[take, columns], target[take, columns], pairs, config["change_threshold"]
                    )
                    .cpu()
                    .numpy()
                )
                offset += len(bank)
            if export is not None:
                if name not in predictions:
                    predictions[name] = np.empty(data.scenes[name]["points"], np.float32)
                predictions[name][sample["point_index"]] = predicted[take, 3].cpu().numpy()
            if response_path is not None:
                count = len(data.scenes[name]["banks"][0])
                if name not in curves:
                    curves[name] = dict(
                        prediction=np.zeros(count),
                        truth=np.zeros(count),
                        points=0,
                        conditions=sample["conditions"][:count].numpy().tolist(),
                    )
                selected = take & facility
                curves[name]["prediction"] += predicted[selected, :count].sum(0).cpu().numpy()
                curves[name]["truth"] += target[selected, :count].sum(0).cpu().numpy()
                curves[name]["points"] += int(selected.sum())
    per_scene = {name: scene_result(r, names) for name, r in records.items()}
    result = macro(list(per_scene.values()))
    result.update(
        per_scene=per_scene,
        facility_mae_raw=float(50 * regional[0, 0] / regional[0, 1]) if regional[0, 1] else None,
        background_mae_raw=float(50 * regional[1, 0] / regional[1, 1]) if regional[1, 1] else None,
        false_block_pct=float(100 * threshold[0] / threshold[1]) if threshold[1] else None,
        false_pass_pct=float(100 * threshold[2] / threshold[3]) if threshold[3] else None,
        false_block_denominator=int(threshold[1]),
        false_pass_denominator=int(threshold[3]),
    )
    if export is not None:
        export.mkdir(parents=True, exist_ok=True)
        for name, values in predictions.items():
            xyz = np.load(data.root / name / "coord.npy")
            np.save(export / f"{name}_prediction.npy", values)
            write_pcd(export / f"{name}_prediction.pcd", xyz, values)
    if response_path is not None:
        for row in curves.values():
            points = row["points"]
            for key in ("prediction", "truth"):
                row[key] = (row[key] / points).tolist() if points else None
            row["region"] = "facility support points"
        write_json(response_path, curves)
    return result


def generations(config):
    return math.ceil(config["stop_epoch"] / config["rotation"]["epochs_per_generation"])


def prepare_pool(config, generation, completed, validation):
    """准备轮换场景池与验证集。"""
    root = workspace_path(config["data"])
    output = workspace_path(config["output"])
    path = root / "generation.json"
    local = deepcopy(config)
    local["progress_context"] = dict(
        completed_epochs=completed,
        generation=generation,
        generations_total=generations(config),
        generation_seeds=generation_seeds(config, generation),
        last_validation=validation,
    )
    write_json(output / "active_config.json", local)
    state = read_json(path) if path.exists() else None
    if state is None or state["index"] != generation or not state["prepared"]:
        torch.cuda.empty_cache()
        with (output / f"generation_{generation:02d}.log").open("a") as stream:
            subprocess.run(
                [
                    config["geometry_python"],
                    "-u",
                    "-m",
                    "utils.Traversability.data.full3d_online",
                    "--config",
                    str(output / "active_config.json"),
                    "--generation",
                    str(generation),
                ],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        state = read_json(path)
    if not state.get("geometry_mapped", False):
        reports = prepare_maps(local)
        meta = read_json(root / "manifest.json")
        state.update(
            geometry_mapped=True,
            training_blocks=sum(r["split"] == "train" for r in meta["blocks"]),
            temporary_bytes=disk_bytes(root / "active"),
            maps=reports,
            features_cached=False,
        )
        write_json(path, state)
        write_json(archive_root(config) / "generations" / f"{generation:02d}.json", state)
    return state


def gradient_norm(module):
    """计算模块参数梯度的总范数。"""
    values = [p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(values).sum().sqrt())


def cpu_state(module):
    """把模块 state_dict 复制到 CPU。"""
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def train_epoch(encoder, head, optimizer, config, epoch, step, pool, validation):
    """Accumulate window gradients without retaining two encoder graphs."""
    data = OnlineBlocks(config, "train", (epoch - 1) % 2)
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(config["seed"] + epoch)).tolist()
    output = workspace_path(config["output"])
    if step == 0:
        counts = {
            (report["scene"], key): value
            for report in pool["maps"] for key, value in report["context_sizes"].items()
        }
        largest = max(order, key=lambda i: counts[data.rows[i]["scene"], data.rows[i]["id"]])
        order = [largest, *[i for i in order if i != largest]]
    accumulation = config["accumulation_steps"]
    updates = math.ceil(len(order) / accumulation)
    pairs = next(iter(data.scenes.values()))["pairs"]
    modules = {
        "encoder": encoder, "adapter": head.adapter,
        "condition_head": head.condition_head, "cost_head": head.cost_head,
    }
    encoder.train()
    head.train()
    totals = defaultdict(float)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    gradients = {}
    before = {name: cpu_state(module) for name, module in modules.items()} if step == 0 else None
    for number, samples in enumerate(loader(data, config, order), 1):
        window = (number - 1) % accumulation
        group_size = min(accumulation, len(order) - (number - 1 - window))
        if window == 0:
            optimizer.zero_grad(set_to_none=True)
        predicted, target, facility, _ = forward_samples(encoder, head, samples, config)
        loss, parts = decoupling_loss(predicted, target, facility, pairs, config)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, window {number}")
        (loss / group_size).backward()
        for key, value in parts.items():
            totals[key] += float(value.detach())
        if window + 1 < group_size:
            continue
        first = step == 0
        log = first or (step + 1) % config["log_every_steps"] == 0
        if log:
            gradients = {name: gradient_norm(module) for name, module in modules.items()}
            assert all(math.isfinite(v) for v in gradients.values()), gradients
        rate = phase_learning_rate(config, epoch - 1 + math.ceil(number / accumulation) / updates)
        optimizer.param_groups[0]["lr"] = rate * config["encoder_learning_rate"] / config["learning_rate"]
        optimizer.param_groups[1]["lr"] = rate
        optimizer.step()
        step += 1
        if first:
            changes = {
                name: max(float((p.detach().cpu() - before[name][key]).abs().max())
                          for key, p in module.named_parameters())
                for name, module in modules.items()
            }
            assert all(v > 0 for v in gradients.values()) and all(v > 0 for v in changes.values())
            write_json(output / "first_update.json", dict(
                epoch=epoch, step=step, true_batch=group_size, conditions=target.shape[1],
                loss=float(loss.detach()), gradients=gradients, max_parameter_change=changes,
                largest_context_points=counts[data.rows[largest]["scene"], data.rows[largest]["id"]],
                peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
                frozen_features_used=False,
            ))
            del before
        if log:
            progress(
                config, "training", completed_epochs=epoch - 1, epoch=epoch, step=step,
                batch=math.ceil(number / accumulation), batches_total=updates,
                generation=pool["index"], generations_total=generations(config),
                generation_seeds=pool["seeds"], loss={k: v / number for k, v in totals.items()},
                gradients=gradients, last_validation=validation,
                learning_rates={g["name"]: g["lr"] for g in optimizer.param_groups},
                peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
                temporary_bytes=pool["temporary_bytes"],
            )
            print(f"EPOCH {epoch}/{config['stop_epoch']} WINDOW {number}/{len(order)} "
                  f"STEP {step} LOSS {float(loss.detach()):.6f}", flush=True)
    torch.cuda.synchronize()
    return (
        dict(
            epoch=epoch, step=step, bank=(epoch - 1) % 2, generation=pool["index"],
            seeds=pool["seeds"], training_blocks=len(data), updates=updates,
            loss={k: v / len(order) for k, v in totals.items()}, elapsed_s=time.perf_counter() - started,
            learning_rates={g["name"]: g["lr"] for g in optimizer.param_groups},
            peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30, gradients=gradients,
            encoder_frozen=False,
        ),
        step,
    )


def train(config, resume=False, stop_after_epoch=None):
    """完整三维在线微调主循环。"""
    root = workspace_path(config["data"])
    output = workspace_path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    window = config["window"]
    if window.get("mode") != MODE or tuple(window["core_size_m"]) != CORE_SIZE or window["context_m"] != HALO:
        raise ValueError("Tiny fine-tuning requires the rolling 8 x 8 x 7 m window")
    if config["batch_size"] != 1 or config["accumulation_steps"] < 1:
        raise ValueError("Use one moving window per forward pass")
    write_json(output / "config.json", config)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    encoder = load_encoder(dict(config, device="cpu"))
    initial_encoder = cpu_state(encoder)
    encoder.to(config["device"]).requires_grad_(True)
    torch.manual_seed(config["seed"])
    head = SlicedCostHead(config).to(config["device"])
    optimizer = torch.optim.AdamW(
        [
            dict(params=encoder.parameters(), lr=config["encoder_minimum_learning_rate"], name="encoder"),
            dict(params=head.parameters(), lr=config["minimum_learning_rate"], name="heads"),
        ],
        weight_decay=config["weight_decay"],
    )
    if resume:
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        encoder.load_state_dict(state["encoder"])
        head.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_random(state["random_state"])
        start = state["epoch"] + 1
        step = state["step"]
        best = state["best_score"]
        history = read_json(output / "history.json")[: state["epoch"]]
        initial = read_json(output / "initial_val.json")
        check = read_json(output / "resume_verification.json")
        check["continuations"].append(
            dict(
                from_epoch=state["epoch"],
                from_step=step,
                optimizer_steps=sorted({int(v["step"]) for v in optimizer.state.values()}),
                scheduler=state["scheduler"],
                learned_encoder_restored=all(
                    torch.equal(v.cpu(), state["encoder"][k]) for k, v in encoder.state_dict().items()
                ),
                random_state_restored=True,
            )
        )
        write_json(output / "resume_verification.json", check)
    else:
        fixed = deepcopy(config)
        fixed["fixed_data"] = str(prepare_fixed(config))
        if not (root / "manifest.json").exists():
            write_json(root / "manifest.json", fixed_manifest(fixed))
        prepare_maps(config)
        initial = evaluate(
            encoder,
            head,
            config,
            "val",
            output / "initial_validation_predictions",
            output / "baseline_responses.json",
        )
        write_json(output / "initialization_verification.json", dict(
            encoder_sha256=config["encoder"]["sha256"],
            head_initialization="random",
            encoder_weights_equal=all(
                torch.equal(v.cpu(), initial_encoder[k]) for k, v in encoder.state_dict().items()
            ),
        ))
        write_json(output / "initial_val.json", initial)
        write_json(output / "history.json", [])
        write_json(output / "resume_verification.json", dict(source_epoch=0, fresh_optimizer=True, continuations=[]))
        history = []
        start = 1
        step = 0
        best = initial["score"]
        print(
            "UNFROZEN INITIAL VALIDATION",
            initial["cost_mae_raw"],
            initial["score"],
            flush=True,
        )

    def payload(epoch, pool):
        """组装微调 checkpoint。"""
        return dict(
            architecture=config["architecture"],
            config=config,
            encoder=cpu_state(encoder),
            model=cpu_state(head),
            optimizer=optimizer.state_dict(),
            scheduler=dict(
                kind="epoch_fraction_warmup_cosine",
                phase_start=0,
                phase_end=config["epochs"],
                epoch_progress=epoch,
                learning_rates={g["name"]: g["lr"] for g in optimizer.param_groups},
            ),
            epoch=epoch,
            step=step,
            best_score=best,
            random_state=random_state(),
            generation=pool,
            conditions=config["condition_names"],
            condition_scale=config["condition_scale"],
            source_checkpoint=config["encoder"]["weights"],
            source_epoch=0,
            encoder_trainable=True,
            frozen_features_used=False,
            geometry_contract="Full 3D contexts and native support queries, map metres, trainable Tiny",
        )

    if not resume:
        save_checkpoint(output / "best.pt", payload(0, None))
        write_json(
            output / "selection.json", dict(epoch=0, score=best, source="initialization", validation=initial)
        )
    target = config["stop_epoch"]
    for epoch in range(start, target + 1):
        previous = history[-1]["validation"] if history else initial
        pool = prepare_pool(config, (epoch - 1) // config["rotation"]["epochs_per_generation"], epoch - 1, previous)
        row, step = train_epoch(encoder, head, optimizer, config, epoch, step, pool, previous)
        validation = evaluate(encoder, head, config, "val")
        row["validation"] = validation
        history.append(row)
        if validation["score"] < best:
            best = validation["score"]
            save_checkpoint(output / "best.pt", payload(epoch, pool))
            write_json(
                output / "selection.json",
                dict(epoch=epoch, score=best, source="online_finetuning", validation=validation),
            )
        save_checkpoint(output / "last.pt", payload(epoch, pool))
        write_json(output / "history.json", history)
        progress(
            config,
            "training",
            completed_epochs=epoch,
            epoch=epoch,
            step=step,
            generation=pool["index"],
            generations_total=generations(config),
            loss=row["loss"],
            last_validation=validation,
            best_score=best,
            gradients=row["gradients"],
            learning_rates=row["learning_rates"],
            peak_cuda_gib=row["peak_cuda_gib"],
            temporary_bytes=pool["temporary_bytes"],
        )
        print(
            f'VALIDATION epoch={epoch} raw_MAE={validation["cost_mae_raw"]:.5f} score={validation["score"]:.6f}',
            flush=True,
        )
        gc.collect()
        if stop_after_epoch is not None and epoch == stop_after_epoch:
            print("CONTROLLED CHECKPOINT STOP", epoch, flush=True)
            return
    selected = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    encoder.load_state_dict(selected["encoder"])
    head.load_state_dict(selected["model"])
    validation = evaluate(
        encoder, head, config, "val", output / "validation_predictions", output / "final_responses.json"
    )
    test = evaluate(encoder, head, config, "test", output / "predictions")
    torch.manual_seed(config["seed"])
    initial_head = SlicedCostHead(config).to(config["device"])
    encoder.load_state_dict(initial_encoder)
    initial_test = evaluate(encoder, initial_head, config, "test", output / "initial_predictions")
    write_json(
        output / "summary.json",
        dict(
            selected_epoch=selected["epoch"],
            completed_epochs=target,
            initial_validation=initial,
            best_validation=validation,
            test=test,
            initial_test=initial_test,
            new_scenes=generations(config) * config["rotation"]["scenes_per_generation"],
            generations=generations(config),
            scheduler_budget_epochs=config["epochs"],
            best_checkpoint=str(output / "best.pt"),
            last_checkpoint=str(output / "last.pt"),
        ),
    )
    last = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
    changed = [k for k, v in last["encoder"].items() if not torch.equal(v, initial_encoder[k])]
    check = dict(
        completed_epoch=last["epoch"],
        selected_epoch=selected["epoch"],
        last_step=last["step"],
        expected_epochs_complete=[r["epoch"] for r in history] == list(range(1, target + 1)),
        expected_step=sum(r["updates"] for r in history),
        encoder_updated_keys=len(changed),
        encoder_total_state_keys=len(last["encoder"]),
        encoder_is_trained=bool(changed),
        best_encoder_is_trained=any(
            not torch.equal(v, initial_encoder[k]) for k, v in selected["encoder"].items()
        ),
        maximum_encoder_change=max(
            float(abs(last["encoder"][k] - initial_encoder[k]).max()) for k in changed
        ),
        optimizer_steps=sorted({int(v["step"]) for v in last["optimizer"]["state"].values()}),
        final_learning_rates={g["name"]: g["lr"] for g in last["optimizer"]["param_groups"]},
        scenes_archived=len(list((archive_root(config) / "scene_archive").glob("scene_*"))),
        rotations_verified=len(list((output / "rotations").glob("*.json"))),
    )
    assert (
        check["expected_epochs_complete"]
        and check["last_step"] == check["expected_step"]
        and check["encoder_is_trained"]
    )
    write_json(output / "training_verification.json", check)
    progress(config, "complete", completed_epochs=target, last_validation=validation)


def main():
    """命令行入口：完整三维微调。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    config = read_json(args.config)
    torch.set_num_threads(config["cpu_threads"])
    train(config, args.resume, args.stop_after_epoch)


if __name__ == "__main__":
    main()
