"""Run all module tests (no pytest needed): python tests/smoke_test.py"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from test_data import test_encode_texts_appends_eos, test_sample_batch_shifts_by_one
from test_linear_attention import (
    test_batched_chunkwise_matches_recurrent,
    test_batched_fp16_error_small,
    test_gdn2_chunkwise_matches_recurrent,
    test_kdaplus_checkpoint_chunks_match,
    test_kdaplus_chunkwise_matches_recurrent,
    test_scalar_chunkwise_matches_recurrent,
    test_tied_scalar_gates_reduce_to_gdn,
    test_wy_chunkwise_matches_recurrent,
    test_wy_fp16_error_small,
)
from test_loss import test_chunked_ce_matches_reference
from test_memory import test_memory_helpers_cpu
from test_model import (
    test_all_linear_variants_step,
    test_default_config_param_count,
    test_fla_impl_fallback_on_cpu,
)
from test_optim import test_muon_factory_and_step

if __name__ == "__main__":
    test_scalar_chunkwise_matches_recurrent()
    test_gdn2_chunkwise_matches_recurrent()
    test_kdaplus_chunkwise_matches_recurrent()
    test_kdaplus_checkpoint_chunks_match()
    test_tied_scalar_gates_reduce_to_gdn()
    test_wy_chunkwise_matches_recurrent()
    test_wy_fp16_error_small()
    test_batched_chunkwise_matches_recurrent()
    test_batched_fp16_error_small()
    test_chunked_ce_matches_reference()
    test_memory_helpers_cpu()
    test_all_linear_variants_step()
    test_fla_impl_fallback_on_cpu()
    test_default_config_param_count()
    test_encode_texts_appends_eos()
    test_sample_batch_shifts_by_one()
    test_muon_factory_and_step()
    print("ALL SMOKE TESTS PASSED")
