import mmap
import os
import struct
from functools import wraps

from model_ab import install_int8_head

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.v1.worker.gpu_worker import Worker

# Two banks, with the final bucket in each bank catching larger shapes.
BUCKETS = 65
COUNTER = struct.Struct("<Q")


class HeadExperimentWorker(Worker):
    def __init__(self, *args, **kwargs):
        if os.environ["HEAD_EXPERIMENT_MODE"] == "int8":
            install_int8_head()
        self._count_logits_rows(os.environ["HEAD_EXPERIMENT_COUNTS"])
        super().__init__(*args, **kwargs)

    @staticmethod
    def _count_logits_rows(filename):
        with open(filename, "w+b") as output:
            output.truncate(2 * BUCKETS * COUNTER.size)
            counters = mmap.mmap(output.fileno(), 0)
        original = LogitsProcessor._apply_head

        @wraps(original)
        def apply(self, lm_head, hidden_states, embedding_bias):
            rows = hidden_states.shape[0]
            takes_int8 = (
                getattr(self, "packed_head", None) is not None
                and rows <= 8
                and embedding_bias is None
            )
            index = (int(takes_int8) * BUCKETS + min(rows, BUCKETS - 1)) * COUNTER.size
            count = COUNTER.unpack_from(counters, index)[0]
            COUNTER.pack_into(counters, index, count + 1)
            return original(self, lm_head, hidden_states, embedding_bias)

        LogitsProcessor._apply_head = apply
