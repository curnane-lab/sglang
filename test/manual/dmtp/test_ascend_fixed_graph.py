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
    @staticmethod
    def runner(graph):
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        cls = DecodeCudaGraphRunner if graph else EagerRunner
        runner = cls.__new__(cls)
        runner.can_run_graph = lambda batch: graph
        if graph:
            runner.backend = SimpleNamespace(replay=lambda *args: None)
        return runner

    def make_worker(self, target_graph=True, draft_graph=True, prefill_graph=False):
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        prefill = self.runner(prefill_graph)
        if prefill_graph:
            self.assertNotIsInstance(prefill, EagerRunner)
        worker = DMTPWorkerV2.__new__(DMTPWorkerV2)
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                decode_cuda_graph_runner=self.runner(target_graph),
                prefill_cuda_graph_runner=prefill,
            )
        )
        worker.draft_model_runner = SimpleNamespace(
            decode_cuda_graph_runner=self.runner(draft_graph),
            prefill_cuda_graph_runner=self.runner(True) if prefill_graph else None,
        )
        return worker

    def install(self, worker, control, mode="on", target="1", draft="1"):
        control.write_text(mode)
        env = {
            "SGLANG_DMTP_ASCEND_TARGET_GRAPH": target,
            "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": draft,
            "DMTP_GRAPH_CONTROL_FILE": str(control),
        }
        with patch.dict(os.environ, env):
            worker._install_graph_experiment()
        return worker

    def test_target_and_draft_controls_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory) / "mode"
            for mode, target_enabled, draft_enabled in (
                ("off", False, False),
                ("target", True, False),
                ("draft", False, True),
                ("on", True, True),
            ):
                with self.subTest(mode=mode):
                    worker = self.install(self.make_worker(), control, mode)
                    self.assertEqual(
                        worker.target_worker.model_runner.decode_cuda_graph_runner.can_run_graph(object()),
                        target_enabled,
                    )
                    self.assertEqual(
                        worker.draft_model_runner.decode_cuda_graph_runner.can_run_graph(object()),
                        draft_enabled,
                    )

    def test_mode_is_read_once_and_draft_only_blocks_target_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory) / "mode"
            worker = self.install(
                self.make_worker(), control, mode="draft", target="0", draft="1"
            )
            target = worker.target_worker.model_runner.decode_cuda_graph_runner
            draft = worker.draft_model_runner.decode_cuda_graph_runner
            control.unlink()
            for _ in range(3):
                self.assertFalse(target.can_run_graph(object()))
                self.assertTrue(draft.can_run_graph(object()))
                self.assertEqual(worker._graph_experiment_mode(), "draft")
            self.assertEqual(getattr(worker, "_target_replay_counts", {}), {})
            self.assertEqual(set(worker._draft_replay_counts), set())

    def test_enabled_graph_rejects_eager_decode_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            control = Path(directory) / "mode"
            for target_graph, draft_graph, target_flag, draft_flag in (
                (False, True, "1", "0"),
                (True, False, "0", "1"),
            ):
                with self.subTest(target=target_flag, draft=draft_flag):
                    worker = self.make_worker(target_graph, draft_graph)
                    with self.assertRaisesRegex(ValueError, "full decode graph capture"):
                        self.install(
                            worker, control, target=target_flag, draft=draft_flag
                        )

    def test_prefill_graph_is_rejected_before_first_request(self):
        with tempfile.TemporaryDirectory() as directory:
            worker = self.make_worker(target_graph=False, prefill_graph=True)
            with self.assertRaisesRegex(ValueError, "eager target prefill"):
                self.install(worker, Path(directory) / "mode")

    def test_parity_forces_fixed_eager_and_restores_graph_state(self):
        anchor = SimpleNamespace(fixed_eager=False, fixed_mode=True)
        original_can_run = Mock(return_value=True)

        def init_metadata(batch):
            anchor.fixed_mode = anchor.fixed_eager

        hidden = torch.arange(16, dtype=torch.float32).reshape(8, 2)
        anchor.visible_slots = torch.arange(16).reshape(1, 16)
        anchor.visible_mask = torch.ones(1, 16, dtype=torch.bool)

        def forward(batch):
            self.assertTrue(anchor.fixed_mode)
            self.assertFalse(runner.can_run_graph(batch))
            return SimpleNamespace(
                logits_output=SimpleNamespace(hidden_states=hidden)
            )

        runner = SimpleNamespace(
            can_run_graph=original_can_run,
            buffers=SimpleNamespace(
                seq_lens=torch.tensor([37]),
                req_pool_indices=torch.tensor([0]),
                out_cache_loc=torch.arange(8),
            ),
        )
        worker = DMTPWorkerV2.__new__(DMTPWorkerV2)
        worker.draft_model_runner = SimpleNamespace(
            decode_cuda_graph_runner=runner,
            attn_backend=SimpleNamespace(
                mtp_anchor_ascend=anchor, init_forward_metadata=init_metadata
            ),
            forward=forward,
        )
        batch = SimpleNamespace(
            seq_lens=torch.tensor([37]),
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(8),
        )
        worker._check_draft_forward_parity(
            batch, 1, SimpleNamespace(hidden_states=hidden)
        )
        self.assertIs(runner.can_run_graph, original_can_run)
        self.assertFalse(anchor.fixed_eager)
        self.assertTrue(anchor.fixed_mode)


class GraphPhaseProfilerTests(unittest.TestCase):
    def test_finish_round_writes_tail_without_another_round(self):
        import json
        from unittest.mock import patch

        class Event:
            def record(self, stream):
                pass

            def query(self):
                return True

            def elapsed_time(self, other):
                return 3.5

        with tempfile.TemporaryDirectory() as directory:
            from sglang.srt.speculative.dmtp_worker import GraphPhaseProfiler

            profiler = GraphPhaseProfiler.__new__(GraphPhaseProfiler)
            profiler.path = Path(directory) / "rank0.jsonl"
            profiler.pending = []
            profiler.current = {"serial": 1, "events": []}
            profiler.round_start = Event()
            profiler.round_wall = 0.0
            with (
                patch("torch.npu.current_stream", return_value=object()),
                patch("torch.npu.Event", return_value=Event()),
                patch("torch.npu.synchronize") as synchronize,
            ):
                profiler.finish_round()
            self.assertEqual(profiler.pending, [])
            self.assertIsNone(profiler.current)
            record = json.loads(profiler.path.read_text())
            self.assertEqual(record["events"][-1]["label"], "round")
            self.assertEqual(record["events"][-1]["npu_ms"], 3.5)
            synchronize.assert_called_once_with()


class AscendPrefixReplayTests(unittest.TestCase):
    def test_graph_recipe_uses_bounded_native_prefix_chunks(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        calls = []

        class Native:
            target_mapping = SimpleNamespace(req_to_token=torch.arange(16).reshape(1, -1))
            worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(16).reshape(1, -1)
                    )
                )
            )
            bridge = None

            def append(self, tokens, hidden, reqs, slots, prefixes, lengths, *, continuation=False):
                calls.append((prefixes, lengths, continuation))
                return (tokens + 1000).reshape(-1, 1)

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = Native()
        controller.ascend_backend = True
        controller.ascend_sequential = False
        controller.native_replay_chunk_size = 4
        controller.final_buffer = torch.tensor([[100], [101]])
        controller.target_hidden_cache = (1000 + torch.arange(16)).reshape(-1, 1)
        controller.states = {}
        controller.request = 0
        controller.trace_dir = None
        controller.two_graphs = False
        request = SimpleNamespace(get_fill_ids=lambda: [*range(8), 100, 101])
        batch = SimpleNamespace(
            extend_lens=[2],
            prefix_lens=[8],
            input_ids=torch.tensor([100, 101]),
            out_cache_loc=torch.tensor([8, 9]),
            req_pool_indices=torch.tensor([0]),
            reqs=[request],
        )
        controller.prefill(batch, torch.tensor([999]), torch.zeros(2, 1))
        self.assertEqual(
            calls,
            [([0], [4], False), ([4], [4], True), ([8], [2], True)],
        )
        self.assertEqual(controller.states[0].hidden.item(), 1999)


    def test_long_initial_prefill_is_bounded_too(self):
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        calls = []

        class Native:
            bridge = None

            def append(self, tokens, hidden, reqs, slots, prefixes, lengths, *, continuation=False):
                calls.append((tokens.tolist(), prefixes, lengths, continuation))
                return (tokens + 1000).reshape(-1, 1)

        controller = MTPFirstController.__new__(MTPFirstController)
        controller.native = Native()
        controller.ascend_backend = True
        controller.ascend_sequential = False
        controller.native_replay_chunk_size = 4
        controller.final_buffer = torch.arange(100, 110).reshape(-1, 1)
        controller.target_hidden_cache = None
        controller.states = {}
        controller.request = 0
        controller.trace_dir = None
        controller.two_graphs = False
        batch = SimpleNamespace(
            extend_lens=[10],
            prefix_lens=[0],
            input_ids=torch.arange(100, 110),
            out_cache_loc=torch.arange(10),
            req_pool_indices=torch.tensor([0]),
            reqs=[SimpleNamespace()],
        )
        controller.prefill(batch, torch.tensor([999]), torch.zeros(10, 1))
        self.assertEqual(
            [(prefixes, lengths, continuation) for _, prefixes, lengths, continuation in calls],
            [([0], [4], False), ([4], [4], True), ([8], [2], True)],
        )
        self.assertEqual(
            [token for tokens, _, _, _ in calls for token in tokens],
            [*range(101, 110), 999],
        )


class GraphRecipeValidationTests(unittest.TestCase):
    def test_parity_switch_requires_draft_graph(self):
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.dmtp_runtime import validate_recipe

        fields = {
            "enable_lora": False,
            "enable_two_batch_overlap": False,
            "enable_unified_memory": False,
            "speculative_dflash_draft_kv_ring": False,
            "disaggregation_mode": "null",
            "speculative_draft_attention_backend": "ascend",
            "quantization": None,
            "enable_strict_thinking": False,
            "enable_hierarchical_cache": False,
            "disable_overlap_schedule": True,
            "page_size": 16,
            "speculative_num_draft_tokens": 8,
            "max_running_requests": 2,
        }
        with (
            get_context().override_server_args(**fields),
            patch.dict(
                os.environ,
                {
                    "SGLANG_DMTP_ASCEND_DRAFT_PARITY_CHECK": "1",
                    "SGLANG_DMTP_ASCEND_DRAFT_GRAPH": "0",
                    "SGLANG_DMTP_ASCEND_TARGET_GRAPH": "0",
                },
            ),
            self.assertRaisesRegex(ValueError, "parity requires"),
        ):
            validate_recipe()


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
