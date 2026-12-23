# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental per-step token budget for the single-GPU AWQ replay."""

from itertools import chain

from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput

MIXED_BUDGET = 384
logger = init_logger(__name__)


class MixedBudgetScheduler(AsyncScheduler):
    """Limit the total token budget when long prefill competes with decode."""

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        budget = self.max_num_scheduled_tokens
        decode_present = any(not request.is_prefill_chunk for request in self.running)
        if budget <= MIXED_BUDGET or not decode_present:
            return super().schedule(throttle_prefills)

        requests = chain(self.running, self.waiting)
        long_prompt_pending = any(
            request.num_prompt_tokens - request.num_computed_tokens > MIXED_BUDGET
            for request in requests
        )
        if not long_prompt_pending:
            return super().schedule(throttle_prefills)

        # Reuse the scheduler's existing budget accounting, ordering and KV handling.
        logger.info_once("Mixed prefill/decode step token budget: %d", MIXED_BUDGET)
        self.max_num_scheduled_tokens = MIXED_BUDGET
        try:
            return super().schedule(throttle_prefills)
        finally:
            self.max_num_scheduled_tokens = budget
