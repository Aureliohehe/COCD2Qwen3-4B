import mmap
import os
from functools import wraps

from model_ab import install_int8_head
from online_worker import BUCKETS, COUNTER

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.v1.worker.gpu_worker import Worker


class ThresholdWorker(Worker):
    def __init__(self, *args, **kwargs):
        self._install_policy()
        super().__init__(*args, **kwargs)

    @staticmethod
    def _install_policy():
        fp16 = LogitsProcessor._apply_head
        # Reuse the preceding experiment's load-time construction of the packed head.
        install_int8_head()
        with open(os.environ["HEAD_EXPERIMENT_GATE"], "w+b") as settings:
            settings.write(bytes([8]))
            settings.flush()
            gate = mmap.mmap(settings.fileno(), 0, access=mmap.ACCESS_READ)
        with open(os.environ["HEAD_EXPERIMENT_COUNTS"], "w+b") as output:
            output.truncate(2 * BUCKETS * COUNTER.size)
            counters = mmap.mmap(output.fileno(), 0)

        @wraps(fp16)
        def apply(self, lm_head, hidden_states, embedding_bias):
            rows = hidden_states.shape[0]
            packed = getattr(self, "packed_head", None)
            takes_int8 = (
                packed is not None and rows <= gate[0] and embedding_bias is None
            )
            index = (int(takes_int8) * BUCKETS + min(rows, BUCKETS - 1)) * COUNTER.size
            count = COUNTER.unpack_from(counters, index)[0]
            COUNTER.pack_into(counters, index, count + 1)
            if takes_int8:
                return packed(hidden_states)
            return fp16(self, lm_head, hidden_states, embedding_bias)

        LogitsProcessor._apply_head = apply
