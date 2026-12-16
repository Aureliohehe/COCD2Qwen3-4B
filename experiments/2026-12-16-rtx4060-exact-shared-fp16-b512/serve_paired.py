import mmap
import os
from functools import wraps

from model_shared import install_shared
from online_worker import BUCKETS, COUNTER

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.v1.worker.gpu_worker import Worker


class PairedServingWorker(Worker):
    def __init__(self, *args, **kwargs):
        if os.environ["HEAD_EXPERIMENT_VARIANT"] == "exact":
            install_shared(exact=True)
        with open(os.environ["HEAD_EXPERIMENT_COUNTS"], "w+b") as output:
            output.truncate(2 * BUCKETS * COUNTER.size)
            counters = mmap.mmap(output.fileno(), 0)
        original = LogitsProcessor._apply_head

        @wraps(original)
        def apply(self, lm_head, hidden_states, embedding_bias):
            rows = hidden_states.shape[0]
            packed = getattr(lm_head.quant_method, "packed", None) is not None
            index = (int(packed) * BUCKETS + min(rows, BUCKETS - 1)) * COUNTER.size
            count = COUNTER.unpack_from(counters, index)[0]
            COUNTER.pack_into(counters, index, count + 1)
            return original(self, lm_head, hidden_states, embedding_bias)

        LogitsProcessor._apply_head = apply
        super().__init__(*args, **kwargs)
