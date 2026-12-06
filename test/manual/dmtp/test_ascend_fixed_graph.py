import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.dmtp_worker import DMTPWorkerV2
from sglang.srt.speculative.mtp_anchor_ascend import AnchorAscendForward


class FixedAnchorMetadataTests(unittest.TestCase):
    def make_adapter(self, native_offset=False):
        backend = SimpleNamespace(
            page_size=16,
            speculative_num_draft_tokens=8,
            forward_mtp=None,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(12000).reshape(2, 6000)
            ),
            graph_mode=False,
        )
        backend.init_forward_metadata = lambda batch: setattr(
            backend, "graph_mode", False
        )

        def init_out_graph(batch, in_capture=False):
            backend.graph_mode = True
            if native_offset:
                batch.seq_lens.add_(8)

        backend.init_forward_metadata_out_graph = init_out_graph
        return backend, AnchorAscendForward(backend)

    def test_right_aligned_window_and_mask_match_dynamic_slots(self):
        backend, adapter = self.make_adapter()
        prefixes = [37, 5000]
        blocks = torch.arange(16).reshape(2, 8) + 12000
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor(prefixes),
            req_pool_indices=torch.tensor([0, 1]),
            out_cache_loc=blocks,
        )
        adapter.prepare_fixed_metadata(batch)
        for index, prefix in enumerate(prefixes):
            kept = min(prefix, 4096)
            expected = backend.req_to_token_pool.req_to_token[
                index, prefix - kept : prefix
            ]
            self.assertTrue(
                torch.equal(
                    adapter.visible_slots[index, 4096 - kept : 4096], expected
                )
            )
            self.assertTrue(
                torch.equal(adapter.visible_slots[index, 4096:], blocks[index])
            )
            self.assertFalse(adapter.visible_mask[index, : 4096 - kept].any())
            self.assertTrue(adapter.visible_mask[index, 4096 - kept :].all())
        self.assertEqual(adapter.fixed_preparations, 1)

    def test_padded_graph_batch_accepts_only_raw_output_slots(self):
        _, adapter = self.make_adapter()
        batch = SimpleNamespace(
            batch_size=2,
            seq_lens=torch.tensor([37, 0]),
            req_pool_indices=torch.tensor([0, 0]),
            out_cache_loc=torch.arange(8),
        )
        adapter.prepare_fixed_metadata(batch)
        self.assertTrue(torch.equal(adapter.visible_slots[0, 4096:], torch.arange(8)))
        self.assertTrue((adapter.visible_slots[1, 4096:] == 0).all())
        self.assertFalse(adapter.visible_mask[1, :4096].any())
        self.assertTrue(adapter.visible_mask[1, 4096:].all())

    def test_metadata_wrappers_select_fixed_only_for_graph_verify(self):
        backend, adapter = self.make_adapter()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            seq_lens=torch.tensor([37]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        backend.init_forward_metadata(batch)
        self.assertFalse(adapter.fixed_mode)
        backend.init_forward_metadata_out_graph(batch)
        self.assertTrue(adapter.fixed_mode)
        self.assertEqual(adapter.fixed_preparations, 0)
        backend.init_forward_metadata_in_graph(batch)
        self.assertEqual(adapter.fixed_preparations, 1)

    def test_in_graph_metadata_unwinds_native_verify_length_offset(self):
        backend, adapter = self.make_adapter(native_offset=True)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            seq_lens=torch.tensor([37]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        backend.init_forward_metadata_out_graph(batch)
        self.assertEqual(batch.seq_lens.item(), 45)
        backend.init_forward_metadata_in_graph(batch)
        expected = backend.req_to_token_pool.req_to_token[0, :37]
        self.assertTrue(
            torch.equal(adapter.visible_slots[0, 4096 - 37 : 4096], expected)
        )
        self.assertEqual(adapter.visible_mask[0].sum().item(), 45)

    def test_capture_dispatches_fixed_attention_without_host_lengths(self):
        _, adapter = self.make_adapter()
        adapter.attention = Mock()
        expected = object()
        adapter.attention.fixed_anchor.return_value = expected
        adapter.fixed_mode = True
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=2,
            out_cache_loc=torch.arange(16),
        )
        with patch("torch.npu.is_current_stream_capturing", return_value=True):
            result = adapter(torch.zeros(16, 2), None, None, object(), batch)
        self.assertIs(result, expected)
        self.assertEqual(adapter.capture_calls, 1)
        self.assertEqual(adapter.eager_calls, 0)
        adapter.attention.fixed_anchor.assert_called_once()


class GraphPhaseControlTests(unittest.TestCase):
    def test_target_and_draft_controls_are_independent(self):
        target = SimpleNamespace(
            can_run_graph=lambda batch: True,
            backend=SimpleNamespace(replay=lambda *args: None),
        )
        draft = SimpleNamespace(
            can_run_graph=lambda batch: True,
            backend=SimpleNamespace(replay=lambda *args: None),
        )
        worker = DMTPWorkerV2.__new__(DMTPWorkerV2)
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(decode_cuda_graph_runner=target)
        )
        worker.draft_model_runner = SimpleNamespace(decode_cuda_graph_runner=draft)
        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory) / "mode"
            env = {
                "SGLANG_DMTP_ASCEND_TARGET_GRAPH": "1",
                "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": "1",
                "DMTP_GRAPH_CONTROL_FILE": str(control),
            }
            with patch.dict(os.environ, env):
                worker._install_graph_experiment()
                for mode, target_enabled, draft_enabled in (
                    ("off", False, False),
                    ("target", True, False),
                    ("draft", False, True),
                    ("on", True, True),
                ):
                    control.write_text(mode)
                    self.assertEqual(target.can_run_graph(object()), target_enabled)
                    self.assertEqual(draft.can_run_graph(object()), draft_enabled)


class SelectorScopeTests(unittest.TestCase):
    def test_draft_graph_does_not_enable_selector_graphs(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = SimpleNamespace(bridge=object())
        controller.two_graphs = False
        controller.worker = SimpleNamespace(
            draft_model_runner=SimpleNamespace(
                decode_cuda_graph_runner=SimpleNamespace(captured_req_width=8)
            )
        )
        env = {
            "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": "1",
            "SGLANG_MTP_PREFIX_CONDITIONER_GRAPH": "0",
            "SGLANG_MTP_PREFIX_HEAD_CONDITIONER_GRAPH": "0",
        }
        with (
            patch.dict(os.environ, env),
            patch(
                "sglang.srt.speculative.dmtp_selector_graph.DMTPSelectorGraphs",
                return_value=SimpleNamespace(last_used=False),
            ) as selector,
        ):
            controller.init_graphs()
        self.assertEqual(selector.call_count, 2)
        self.assertTrue(
            all(not call.kwargs["enable_graph"] for call in selector.call_args_list)
        )


class DecodeGraphCaptureTests(unittest.TestCase):
    def test_ascend_anchor_adapter_passes_draft_capture_guard(self):
        class CaptureReached(Exception):
            pass

        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.ragged_verify_mode = False
        runner.captured_req_width = 8
        runner.model_runner = SimpleNamespace(
            model=SimpleNamespace(mtp_prefix_graph_preconditioned=True)
        )
        forward_batch = SimpleNamespace(moe_num_token_non_padded=None)
        runner.capture_prepare = Mock(
            return_value=(forward_batch, SimpleNamespace(mtp_anchor_ascend=object()), None)
        )
        runner.tbo_plugin = SimpleNamespace(
            capture_one_batch_size=Mock(side_effect=CaptureReached)
        )
        config = SimpleNamespace(graph=SimpleNamespace(debug_cuda_graph=False))
        with patch(
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner.get_exec",
            return_value=config,
        ):
            with self.assertRaises(CaptureReached):
                runner.capture_one_shape(1, Mock())
        self.assertTrue(forward_batch.mtp_prefix_scheduler_ready)
        self.assertTrue(forward_batch.mtp_prefix_preconditioned)


if __name__ == "__main__":
    unittest.main()
