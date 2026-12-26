from dataclasses import dataclass, replace

SUPPORTED_CGF_GROUP_RANKS = (1, 2, 4, 8, 16, 32, 64, 128)
MODEL_NAMES = {
    "llama31_8b_instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen3_8b": "Qwen/Qwen3-8B",
    "qwen3_32b": "Qwen/Qwen3-32B",
}


@dataclass(frozen=True)
class DecodeConfig:
    model_profile: str = "llama31_8b_instruct"
    model_dtype: str = "bfloat16"
    methods: tuple = ("cgf_mq_native",)
    budget_tokens: tuple = (256, 512)
    batch_size: int = 1
    block_size_tokens: int = 16
    sink_blocks: int = 1
    recent_blocks: int = 2
    cgf_group_rank: int = 4
    headroom_gb: float = 18.0
    default_max_new_tokens: int = 1024
    runtime_context_tokens: int | None = None

    def _check(self):
        if self.model_profile not in MODEL_NAMES or self.methods != ("cgf_mq_native",):
            raise ValueError("unsupported model or method")
        if (self.batch_size, self.block_size_tokens, self.sink_blocks, self.recent_blocks) != (
            1,
            16,
            1,
            2,
        ):
            raise ValueError("requires batch1, block16 and budget-inclusive sink1/recent2")
        if self.cgf_group_rank not in SUPPORTED_CGF_GROUP_RANKS:
            raise ValueError("unsupported variance-group count")
        for budget in self.budget_tokens:
            self.blocks_for_budget(budget)

    def blocks_for_budget(self, budget):
        if budget < 48 or budget % 16:
            raise ValueError("budget must be a multiple of 16 and include three forced blocks")
        return budget // 16

    def resolve_model(self, override=None):
        return override or MODEL_NAMES[self.model_profile]


DEFAULT_CONFIG = DecodeConfig()


def load_config(*, model_profile="llama31_8b_instruct"):
    config = replace(DEFAULT_CONFIG, model_profile=model_profile)
    config._check()
    return config
