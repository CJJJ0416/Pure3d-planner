"""Compute C in the CostField Python environment over subprocess pipes."""

import argparse
from dataclasses import asdict
import io
import json
import os
import re
import select
import struct
import subprocess
import sys
import time

import numpy as np

from ..config.field_settings import FieldSettings

PACKET_LENGTH = struct.Struct("!I")
MAX_PACKET_BYTES = 16 * 1024 * 1024
QUERY_TIMEOUT_S = 5.0


def encode(**arrays):
    """把数组字典编码为带长度前缀的二进制包。"""
    payload = io.BytesIO()
    np.savez(payload, **arrays)
    return PACKET_LENGTH.pack(payload.tell()) + payload.getvalue()


def receive(read):
    """从数据流读取并解码一个风险查询响应包。"""
    header = read(PACKET_LENGTH.size)
    if len(header) != PACKET_LENGTH.size:
        raise EOFError("CostField worker closed its connection")
    (size,) = PACKET_LENGTH.unpack(header)
    if size > MAX_PACKET_BYTES:
        raise ValueError("CostField worker packet exceeds its size limit")
    payload = read(size)
    if len(payload) != size:
        raise EOFError("Truncated CostField worker packet")
    with np.load(io.BytesIO(payload), allow_pickle=False) as packet:
        return dict(packet)


class RiskWorker:
    """Keep the model loaded across queries and restart after pipe failures."""

    def __init__(self, python, checkpoint, device="cpu"):
        self.command = [python, "-m", __name__, "--checkpoint", str(checkpoint), "--device", device]
        self.process = None

    def _start(self):
        env = os.environ.copy()
        preload = re.split(r"[:\s]+", env.pop("LD_PRELOAD", ""))
        # The Gazebo controller's native Torch is incompatible with the CostField Python wheel.
        kept = [path for path in preload if path and os.path.basename(path) != "libtorch_cpu.so"]
        if kept:
            env["LD_PRELOAD"] = ":".join(kept)
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        for pipe in (self.process.stdin, self.process.stdout):
            os.set_blocking(pipe.fileno(), False)

    def query(self, graph, body, body_height, bounds):
        """向常驻风险 worker 发送栅格/状态查询并读取结果。"""
        try:
            if self.process is None:
                self._start()
            tomo = graph.tomo
            # Derive the same admitted-cell order from the raster on both sides.
            packet = memoryview(
                encode(
                    cost=tomo.cost,
                    ground=tomo.ground,
                    origin=tomo.origin,
                    resolution=tomo.resolution,
                    body=body,
                    body_height=body_height,
                    center=bounds.mean(axis=0)[:2],
                    field_options=json.dumps(asdict(tomo.field)),
                )
            )
            deadline = time.monotonic() + QUERY_TIMEOUT_S
            pipe = self.process.stdin.fileno()
            while packet:
                if not select.select([], [pipe], [], max(0.0, deadline - time.monotonic()))[1]:
                    raise TimeoutError("CostField request timed out")
                packet = packet[os.write(pipe, packet) :]
            return receive(lambda length: self.read(length, deadline))["distance"]
        except (ValueError, EOFError, OSError):
            self.close()
            raise

    def read(self, length, deadline):
        """在截止时间内从管道读取指定字节数。"""
        pipe = self.process.stdout.fileno()
        data = bytearray()
        while len(data) < length:
            if not select.select([pipe], [], [], max(0.0, deadline - time.monotonic()))[0]:
                raise TimeoutError("CostField response timed out")
            chunk = os.read(pipe, length - len(data))
            if not chunk:
                break
            data.extend(chunk)
        return data

    def close(self):
        """关闭风险 worker 进程与管道。"""
        if self.process is not None:
            self.process.stdin.close()
            self.process.stdout.close()
            try:
                self.process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None


def main():
    """命令行入口：启动风险推理 worker。"""
    import torch

    from ..plan_env.cost_field.risk_distance import RiskDistanceField
    from ..plan_env.cost_field.tomogram import Tomogram

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if torch.device(args.device).type == "cuda":
        # Keep the risk scores close to CPU FP32 before they rank MPPI candidates.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    field = RiskDistanceField.from_checkpoint(args.checkpoint, device=args.device)
    while True:
        try:
            packet = receive(sys.stdin.buffer.read)
        except EOFError:
            return
        field_options = FieldSettings(**json.loads(str(packet["field_options"])))
        tomo = Tomogram(
            packet["cost"], packet["ground"], packet["origin"], float(packet["resolution"]), True, field_options,
        )
        distance = field.query_cells(
            tomo, np.argwhere(tomo.admitted), packet["body"],
            body_height=float(packet["body_height"]), context_xy=packet["center"],
        )
        sys.stdout.buffer.write(encode(distance=distance))
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
