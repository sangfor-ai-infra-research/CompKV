from functools import cache
from pathlib import Path

import torch
import triton

from kv_decode.compkv.attention import CompKVAttention, build_directory


@cache
def load_offload_extension():
    from torch.utils.cpp_extension import load

    return load(name="compkv_offload_paged_ext", sources=[str(Path(__file__).resolve().parent / "paged_ext.cpp")],
                extra_cflags=["-O3", "-fopenmp"], extra_ldflags=["-fopenmp"],
                build_directory=build_directory("offload"), verbose=True)


def pinned(shape, dtype=torch.float32):
    return torch.empty(shape, dtype=dtype, pin_memory=True)


class Staging:
    def __init__(self):
        self.buffers = {}

    def get(self, name, shape, dtype, device):
        key = (name, tuple(shape), dtype, str(device))
        if key not in self.buffers:
            self.buffers[key] = (pinned(shape, dtype) if device == "pinned"
                                 else torch.empty(shape, dtype=dtype, device=device))
        return self.buffers[key]


class OffloadAttention(CompKVAttention):
    def __init__(self, query, key, value, budget, rank=4, *, staging, dense=False):
        super().__init__(query, key, value, budget, rank, dense=dense)
        self.paged = load_offload_extension()
        device, h = key.device, self.heads
        self.host_pages = pinned(self.pages.shape, self.pages.dtype)
        self.host_pages.copy_(self.pages)
        page_shape = self.pages.shape[1:]
        self.done, self.ids_ready, self.scored, self.selected, self.finished, self.select_copied = (
            torch.cuda.Event() for _ in range(6))
        self.host_current = pinned((2, h, 128), key.dtype)
        if dense:
            self.pages = staging.get("full", self.pages.shape, key.dtype, device)
            return
        slots = budget // 16
        self.pages = staging.get("selected", (slots, *page_shape), key.dtype, device)
        self.host_selected = staging.get("selected", (slots, *page_shape), key.dtype, "pinned")
        self.local_ids = torch.arange(slots, device=device, dtype=torch.int32).expand(h, -1).contiguous()
        self.host_ids = pinned((h, slots), torch.int32)
        buffer = self.state.buffer
        self.host_summary = pinned(buffer.shape)
        self.host_summary.copy_(buffer)
        select = buffer.numel() - h * self.state.capacity * 128
        self.gpu_select, self.gpu_tail = buffer[:select], buffer[select:]
        self.host_select, self.host_tail = self.host_summary[:select], self.host_summary[select:]
        update = self.state.update.numel()
        self.gpu_payload = torch.empty(update + h * 128, device=device)
        self.host_payload = pinned(self.gpu_payload.shape)
        self.state.update = self.gpu_payload[:update]
        self.host_update = self.host_payload[:update]
        self.gpu_current = self.gpu_payload[update:].view(torch.bfloat16).view(2, h, 128)
        self.host_current = self.host_payload[update:].view(torch.bfloat16).view(2, h, 128)

    def append(self, key, value):
        position = self.length
        if self.dense:
            self.host_current[0].copy_(key, non_blocking=True)
            self.host_current[1].copy_(value, non_blocking=True)
        else:
            self.state.append(key, value, publish=False, current=self.gpu_current)
            self.host_payload.copy_(self.gpu_payload, non_blocking=True)
        self.ids_ready.record()
        self.ids_ready.synchronize()
        self.paged.write_token(self.host_pages, self.host_current, position)
        if not self.dense:
            self.paged.write_summary(self.host_summary, self.host_update, position // 16, self.heads,
                                     self.state.capacity, self.rank)
        self.length += 1
        self.blocks = triton.cdiv(self.length, 16)

    def exact(self):
        if self.dense:
            return super().exact()
        slots = self.budget // 16
        plan, indptr, _, _ = self.joint_plans[min(slots, self.blocks)]
        (plan.run_partial if plan.partitions else plan.run)(
            self.query, self.pages, self.local_ids, indptr, self.work["exact_output"], self.work["exact_lse"],
            (slots - 1) * 16 + (self.length - 1) % 16 + 1)

    def fetch(self):
        self.host_ids.copy_(self.ids, non_blocking=True)
        self.ids_ready.record()
        self.ids_ready.synchronize()
        self.paged.gather(self.host_pages, self.host_ids, self.host_selected)
        self.pages.copy_(self.host_selected, non_blocking=True)

    def core(self):
        main = torch.cuda.current_stream()
        if self.dense:
            self.pages[:self.blocks].copy_(self.host_pages[:self.blocks], non_blocking=True)
            self.exact()
            return self.output
        if self.blocks <= self.budget // 16:
            raise ValueError("the context must exceed the budget")
        # Selection statistics go first at full PCIe bandwidth; the mean values follow on the auxiliary stream.
        self.gpu_select.copy_(self.host_select, non_blocking=True)
        self.select_copied.record(main)
        with torch.cuda.stream(self.aux):
            self.aux.wait_event(self.select_copied)
            self.gpu_tail.copy_(self.host_tail, non_blocking=True)
        self.score()
        self.scored.record(main)
        with torch.cuda.stream(self.aux):
            self.aux.wait_event(self.scored)
            self.all_mean()
        self.select()
        self.selected.record(main)
        with torch.cuda.stream(self.aux):
            self.aux.wait_event(self.selected)
            self.selected_mean()
            self.finished.record(self.aux)
        self.fetch()
        self.exact()
        main.wait_event(self.finished)
        self.merge()
        return self.output

    def offload_step(self):
        self.core()
        self.done.record()
