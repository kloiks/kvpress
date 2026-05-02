# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from benchmarks.aime25.calculate_metrics import calculate_metrics as aime25_scorer
from benchmarks.infinite_bench.calculate_metrics import calculate_metrics as infinite_bench_scorer
from benchmarks.longbench.calculate_metrics import calculate_metrics as longbench_scorer
from benchmarks.longbench.calculate_metrics import calculate_metrics_e as longbench_scorer_e
from benchmarks.longbenchv2.calculate_metrics import calculate_metrics as longbenchv2_scorer
from benchmarks.loogle.calculate_metrics import calculate_metrics as loogle_scorer
from benchmarks.math500.calculate_metrics import calculate_metrics as math500_scorer
from benchmarks.needle_in_haystack.calculate_metrics import calculate_metrics as needle_in_haystack_scorer
from benchmarks.ruler.calculate_metrics import calculate_metrics as ruler_scorer
from benchmarks.zero_scrolls.calculate_metrics import calculate_metrics as zero_scrolls_scorer

LAYERS = 28

from kvpress import (
    AdaKVPress,
    BlockPress,
    ChunkKVPress,
    CompactorPress,
    ComposedPress,
    CriticalAdaKVPress,
    CriticalKVPress,
    CURPress,
    DecodingPress,
    DMSPress,
    DuoAttentionPress,
    ExpectedAttentionPress,
    FastKVzipPress,
    FinchPress,
    KeyDiffPress,
    KnormPress,
    KVzapPress,
    KVzipPress,
    LagKVPress,
    ObservedAttentionPress,
    PyramidKVPress,
    QFilterPress,
    RandomPress,
    SnapKVPress,
    StreamingLLMPress,
    ThinKPress,
    SimLayerKVPress,
    PerLayerCompressionPress,
    TOVAPress,
)

# cr_conservative = [0.0] * 32
# for i in range(0, 8):    cr_conservative[i] = 0.6
# for i in range(8, 16):   cr_conservative[i] = 0.0
# for i in range(16, 20):  cr_conservative[i] = 0.4
# for i in range(20, 32):  cr_conservative[i] = 0.6

# cr_aggressive = [0.0] * 32
# for i in range(0, 8):    cr_aggressive[i] = 0.8
# for i in range(8, 16):   cr_aggressive[i] = 0.2
# for i in range(16, 20):  cr_aggressive[i] = 0.6
# for i in range(20, 32):  cr_aggressive[i] = 0.8


cr_conservative = [0.0] * 28
for i in range(0, 7):    cr_conservative[i] = 0.6
for i in range(7, 14):   cr_conservative[i] = 0.0
for i in range(14, 21):  cr_conservative[i] = 0.4
for i in range(21, 28):  cr_conservative[i] = 0.6

cr_aggressive = [0.0] * 28
for i in range(0, 7):    cr_aggressive[i] = 0.8
for i in range(7, 14):   cr_aggressive[i] = 0.2
for i in range(14, 21):  cr_aggressive[i] = 0.6
for i in range(21, 28):  cr_aggressive[i] = 0.8

# These dictionaries define the available datasets, scorers, and KVPress methods for evaluation.
DATASET_REGISTRY = {
    "loogle": "simonjegou/loogle",
    "ruler": "simonjegou/ruler",
    "zero_scrolls": "simonjegou/zero_scrolls",
    "infinitebench": "MaxJeblick/InfiniteBench",
    "longbench": "Xnhyacinth/LongBench",
    "longbench-e": "Xnhyacinth/LongBench",
    "longbench-v2": "simonjegou/LongBench-v2",
    "needle_in_haystack": "alessiodevoto/paul_graham_essays",
    # Datasets used to be used for decoding compression
    "aime25": "alessiodevoto/aime25",
    "math500": "alessiodevoto/math500",
}

SCORER_REGISTRY = {
    "loogle": loogle_scorer,
    "ruler": ruler_scorer,
    "zero_scrolls": zero_scrolls_scorer,
    "infinitebench": infinite_bench_scorer,
    "longbench": longbench_scorer,
    "longbench-e": longbench_scorer_e,
    "longbench-v2": longbenchv2_scorer,
    "needle_in_haystack": needle_in_haystack_scorer,
    "aime25": aime25_scorer,
    "math500": math500_scorer,
}


# Composed variants
var1_lagkv_cr = [0.0] * 28
for i in range(0, 7):    var1_lagkv_cr[i] = 0.6
for i in range(7, 14):    var1_lagkv_cr[i] = 0.2
for i in range(14, 21):    var1_lagkv_cr[i] = 0.2
for i in range(21, 28):    var1_lagkv_cr[i] = 0.0
var1_ea_cr = [0.0] * 28
for i in range(21, 28):    var1_ea_cr[i] = 0.2

var2_tova_cr = [0.0] * 28
for i in range(0, 7):    var2_tova_cr[i] = 0.2
for i in range(7, 14):    var2_tova_cr[i] = 0.2
for i in range(14, 21):    var2_tova_cr[i] = 0.2
for i in range(21, 28):    var2_tova_cr[i] = 0.0
var2_ea_cr = [0.0] * 28
for i in range(21, 28):    var2_ea_cr[i] = 0.2


var3_compactor_cr = [0.0] * 28
for i in range(0, 7):    var3_compactor_cr[i] = 0.2
for i in range(7, 14):    var3_compactor_cr[i] = 0.2
for i in range(14, 21):    var3_compactor_cr[i] = 0.2
for i in range(21, 28):    var3_compactor_cr[i] = 0.0
var3_ea_cr = [0.0] * 28
for i in range(21, 28):    var3_ea_cr[i] = 0.2

var4_lagkv_cr = [0.0] * 28
for i in range(0, 7):    var4_lagkv_cr[i] = 0.2
for i in range(7, 14):    var4_lagkv_cr[i] = 0.0
for i in range(14, 21):    var4_lagkv_cr[i] = 0.0
for i in range(21, 28):    var4_lagkv_cr[i] = 0.0
var4_tova_cr = [0.0] * 28
for i in range(0, 7):    var4_tova_cr[i] = 0.0
for i in range(7, 14):    var4_tova_cr[i] = 0.6
for i in range(14, 21):    var4_tova_cr[i] = 0.6
for i in range(21, 28):    var4_tova_cr[i] = 0.2


PRESS_REGISTRY = {
    "adakv_snapkv": AdaKVPress(SnapKVPress()),
    "block_keydiff": BlockPress(press=KeyDiffPress(), block_size=128),
    "chunkkv": ChunkKVPress(press=SnapKVPress(), chunk_length=20),
    "critical_adakv_expected_attention": CriticalAdaKVPress(ExpectedAttentionPress(use_vnorm=False)),
    "critical_adakv_snapkv": CriticalAdaKVPress(SnapKVPress()),
    "critical_expected_attention": CriticalKVPress(ExpectedAttentionPress(use_vnorm=False)),
    "critical_snapkv": CriticalKVPress(SnapKVPress()),
    "cur": CURPress(),
    "duo_attention": DuoAttentionPress(),
    "duo_attention_on_the_fly": DuoAttentionPress(on_the_fly_scoring=True),
    "expected_attention": AdaKVPress(ExpectedAttentionPress(epsilon=1e-2)),
    "fastkvzip": FastKVzipPress(),
    "finch": FinchPress(),
    "keydiff": KeyDiffPress(),
    "kvzip": KVzipPress(),
    "kvzip_plus": KVzipPress(kvzip_plus_normalization=True),
    "kvzap_linear": DMSPress(press=KVzapPress(model_type="linear")),
    "kvzap_mlp": DMSPress(press=KVzapPress(model_type="mlp")),
    "kvzap_mlp_head": KVzapPress(model_type="mlp"),
    "kvzap_mlp_layer": AdaKVPress(KVzapPress(model_type="mlp")),
    "lagkv": LagKVPress(),
    "knorm": KnormPress(),
    "observed_attention": ObservedAttentionPress(),
    "pyramidkv": PyramidKVPress(),
    "qfilter": QFilterPress(),
    "random": RandomPress(),
    "snap_think": ComposedPress([SnapKVPress(), ThinKPress()]),
    "snapkv": SnapKVPress(),
    "streaming_llm": StreamingLLMPress(),
    "simlayer_kv": SimLayerKVPress(),
    "simlayer_kv_lt0.90": SimLayerKVPress(lazy_threshold=0.9),
    "simlayer_kv_lt0.80": SimLayerKVPress(lazy_threshold=0.8),
    "simlayer_kv_lt0.65": SimLayerKVPress(lazy_threshold=0.65),
    "simlayer_kv_lt0.50": SimLayerKVPress(lazy_threshold=0.5),
    "think": ThinKPress(),
    "tova": TOVAPress(),
    "compactor": CompactorPress(),
    "adakv_compactor": AdaKVPress(CompactorPress()),
    "no_press": None,
    "decoding_knorm": DecodingPress(base_press=KnormPress()),
    "decoding_streaming_llm": DecodingPress(base_press=StreamingLLMPress()),
    "decoding_qfilter": DecodingPress(base_press=QFilterPress()),
    "decoding_adakv_expected_attention_e2": DecodingPress(base_press=AdaKVPress(ExpectedAttentionPress(epsilon=1e-2))),
    "decoding_adakv_snapkv": DecodingPress(base_press=AdaKVPress(SnapKVPress())),
    "decoding_keydiff": DecodingPress(base_press=KeyDiffPress()),
    "composed_conservative": ComposedPress(presses=[
        PerLayerCompressionPress(press=LagKVPress(), compression_ratios=cr_conservative),
        ThinKPress(key_channel_compression_ratio=0.4),
    ]),
    "composed_aggressive": ComposedPress(presses=[
        PerLayerCompressionPress(press=LagKVPress(), compression_ratios=cr_aggressive),
        ThinKPress(key_channel_compression_ratio=0.4),
    ]),
    "LagKV_EA": ComposedPress(presses=[
        PerLayerCompressionPress(press=LagKVPress(), compression_ratios=var1_lagkv_cr),
        PerLayerCompressionPress(press=ExpectedAttentionPress(), compression_ratios=var1_ea_cr),
    ]),
    "TOVA_EA": ComposedPress(presses=[
        PerLayerCompressionPress(press=TOVAPress(), compression_ratios=var2_tova_cr),
        PerLayerCompressionPress(press=ExpectedAttentionPress(), compression_ratios=var2_ea_cr),
    ]),
    "LagKV_TOVA": ComposedPress(presses=[
        PerLayerCompressionPress(press=LagKVPress(), compression_ratios=var4_lagkv_cr),
        PerLayerCompressionPress(press=TOVAPress(), compression_ratios=var4_tova_cr),
    ]),
}