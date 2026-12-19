from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs # 支持的并发请求数量，？为什么一轮中要限制并发的请求数量呢
        self.max_num_batched_tokens = config.max_num_batched_tokens # 一轮中支持的最大token数量，超了的话可能会爆KV cache 
        self.eos = config.eos # 不知道是啥
        self.block_size = config.kvcache_block_size # 设置文件读取的
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size) # kv block管理，每个block有自己的被引用数量，空闲的block，已经被分配的block等等。
        # 我现在想不到一个特别好的类比，有点像extend版本的LRU cache，其中包含了更多的信息
        self.waiting: deque[Sequence] = deque() # 没有分配KV cache的seq，暂时跑不了
        self.running: deque[Sequence] = deque() # 分配了KV cache的seq

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        """返回 (本步要跑的序列, 是否为 prefill 步)。prefill 优先，没有可 prefill 的才做 decode。"""
        prefill_batch = self._schedule_prefill()
        if prefill_batch:
            return prefill_batch, True
        return self._schedule_decode(), False

    # ---------------- prefill ----------------

    def _schedule_prefill(self) -> list[Sequence]:
        """按 FIFO 从 waiting 取序列做 prefill，受序列数和 token 预算限制。
        只有批次里的第一条序列允许被分块（chunked prefill）。"""
        batch: list[Sequence] = []
        token_budget = self.max_num_batched_tokens

        while self.waiting and len(batch) < self.max_num_seqs and token_budget > 0:
            seq = self.waiting[0]                  # 只看队首，不跳过（严格 FIFO）
            is_new = not seq.block_table           # 还没分配过 KV 块（不是分块 prefill 的后续部分）

            # 1. 算出这条序列还需要 prefill 多少 token；根据当前sequence是否已经分配过token分情况讨论
            if is_new:
                num_cached_blocks = self.block_manager.can_allocate(seq)
                # KV 块不够：队首进不来，后面的也不让插队
                if num_cached_blocks == -1:
                    break
                tokens_needed = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                tokens_needed = seq.num_tokens - seq.num_cached_tokens

            # 2. 预算不够时，只有批次里的第一条可以分块，其他的留到下一步
            if tokens_needed > token_budget and batch:
                break

            # 3. 确定要调度了，才真正分配 KV 块
            if is_new:
                self.block_manager.allocate(seq, num_cached_blocks)   # 把 block id 写进 seq.block_table
            
            # 根据这一步中已经schedule的token数量更新token budget
            seq.num_scheduled_tokens = min(tokens_needed, token_budget)
            token_budget -= seq.num_scheduled_tokens
            batch.append(seq)

            # 这一步prefill_done说明当前seq已经完全处于scheduled状态并且kv cache存好了，move_to_running，然后这个seq就处理完了 可以继续loop去找下一个seq
            # 否则说明当前处理的是队列中的第一个seq，并且没有能够全部放到kv cache里。既然只有第一个seq可以分块，再跑后面的就没意义了，参考step #2 直接break
            prefill_done = seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens
            if not prefill_done:
                break                              
            self._move_to_running(seq)

        return batch

    def _move_to_running(self, seq: Sequence) -> None:
        seq.status = SequenceStatus.RUNNING
        self.waiting.popleft()
        self.running.append(seq)

    # ---------------- decode ----------------

    def _schedule_decode(self) -> list[Sequence]:
        """每条 running 序列各生成 1 个 token；检测KV block够不够用，KV 块不够时从队尾开始抢占，
        当可以append时更新seq状态，这轮batch跑的seq，等等"""
        batch: list[Sequence] = []

        while self.running and len(batch) < self.max_num_seqs:
            seq = self.running.popleft()
            if not self._make_room_for(seq):
                continue                           # seq 自己被抢占回 waiting 了

            seq.num_scheduled_tokens = 1
            seq.is_prefill = False
            self.block_manager.may_append(seq)
            batch.append(seq)

        assert batch, "decode step scheduled no sequences"
        # 本步调度的序列放回 running 队首，保持原有顺序（优先级）
        self.running.extendleft(reversed(batch))
        return batch

    def _make_room_for(self, seq: Sequence) -> bool:
        """ 确保 seq 能再追加 1 个 token 的 KV。空间不够就从 running 队尾
        （最晚进入、优先级最低）开始抢占。
        连别人都抢占光了还不够，就抢占 seq 自己。
        返回 seq 是否还能继续本步。"""
        while not self.block_manager.can_append(seq):
            if not self.running:
                # 这种情况基本不会遇到；一个seq的长度把整个kv cache都占满了 但是还不够，这样的话说明配置有问题，分配的kv cache太小，max_model_len也不够
                self.preempt(seq)
                return False
            self.preempt(self.running.pop())
        return True

    # 这个函数的作用就是pop某个已经scheduled好的seq；deallocate这个seq中所有的memeory block，reset seq状态，等等
    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
