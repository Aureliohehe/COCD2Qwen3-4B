# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the experimental budget and restoration without allocating a GPU."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from mixed_budget import MIXED_BUDGET, AsyncScheduler, MixedBudgetScheduler


def request(prefill, prompt, computed=0):
    return SimpleNamespace(
        is_prefill_chunk=prefill, num_prompt_tokens=prompt, num_computed_tokens=computed
    )


class BudgetCheck(TestCase):
    def setUp(self):
        self.scheduler = object.__new__(MixedBudgetScheduler)
        self.scheduler.max_num_scheduled_tokens = 1024
        self.decoder = request(False, 64, 70)

    def effective_budget(self, running, waiting):
        self.scheduler.running = running
        self.scheduler.waiting = waiting
        with patch.object(
            AsyncScheduler, "schedule", lambda self, _: self.max_num_scheduled_tokens
        ):
            return self.scheduler.schedule()

    def test_only_caps_competing_long_prefill(self):
        long = request(True, 1536)
        self.assertEqual(self.effective_budget([self.decoder], [long]), MIXED_BUDGET)
        self.assertEqual(self.effective_budget([self.decoder, long], []), MIXED_BUDGET)
        self.assertEqual(self.effective_budget([long], []), 1024)
        self.assertEqual(
            self.effective_budget([self.decoder], [request(True, 64)]), 1024
        )
        pending_tail = request(True, 1536, 1280)
        self.assertEqual(self.effective_budget([self.decoder, pending_tail], []), 1024)
        self.assertEqual(self.scheduler.max_num_scheduled_tokens, 1024)

    def test_preserves_lower_budget(self):
        self.scheduler.max_num_scheduled_tokens = 256
        self.assertEqual(
            self.effective_budget([self.decoder], [request(True, 1536)]), 256
        )

    def test_exception_restores_original_budget(self):
        self.scheduler.running = [self.decoder]
        self.scheduler.waiting = [request(True, 1536)]
        with (
            patch.object(AsyncScheduler, "schedule", side_effect=RuntimeError("test")),
            self.assertRaisesRegex(RuntimeError, "test"),
        ):
            self.scheduler.schedule()
        self.assertEqual(self.scheduler.max_num_scheduled_tokens, 1024)


if __name__ == "__main__":
    main()
