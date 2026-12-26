"""Compare the two KV placements across page boundaries."""

import unittest

import torch

from kv_decode.compkv.attention import CompKVAttention
from kv_decode.compkv_offload.paged import OffloadAttention, Staging


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9,
    "paged latency kernels require compute capability 9.0 or higher",
)
class OffloadTests(unittest.TestCase):
    @torch.inference_mode()
    def test_offload_matches_resident(self):
        torch.manual_seed(7)
        steps = 40
        prefill = 32768 - steps
        q = torch.randn(32, prefill, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(8, prefill, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        future = torch.randn(steps, 48, 128, device="cuda", dtype=torch.bfloat16)
        for budget in (256, 512):
            with self.subTest(budget=budget):
                resident = CompKVAttention(q, k, v, budget)
                offload = OffloadAttention(q, k, v, budget, staging=Staging())
                try:
                    for item in future:
                        query, key, value = item.split((32, 8, 8))
                        for op in (resident, offload):
                            op.query = query.view(8, 4, 128)
                            op.append(key, value)
                        resident.core()
                        offload.offload_step()
                        offload.done.synchronize()
                        # CUDA can write the same selected blocks in a different order.
                        self.assertTrue(torch.equal(
                            resident.ids.sort().values, offload.ids.sort().values
                        ))
                        torch.testing.assert_close(
                            offload.output, resident.output, atol=2e-3, rtol=1e-2
                        )
                    self.assertEqual(offload.length, prefill + steps)
                finally:
                    offload.close()
                    resident.close()
