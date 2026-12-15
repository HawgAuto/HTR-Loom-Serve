# Bare-host native C++20 htr-loom-serve build (zero Docker, zero PyTorch, zero ROCm userspace)
HRX_ROOT  ?= ../hrx-system
HRX_INC   := $(HRX_ROOT)/libhrx/include
HRX_LIB   := $(HRX_ROOT)/bazel-bin/libhrx/src/libhrx
LOOM_COMP ?= loom-compile

CXX       := g++
CXXFLAGS  := -O3 -std=c++20 -Wall -Wextra -Werror -march=native -I$(HRX_INC) -Isrc
LDFLAGS   := -L$(HRX_LIB) -Wl,-rpath,$(HRX_LIB) -lhrx -lpthread -lm

BUILD     := build
RT_SRCS   := src/hrx_ctx.cpp src/safetensors.cpp src/ernie55_weights.cpp
RT_OBJS := $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/ernie55_weights.o $(BUILD)/tokenizer.o $(BUILD)/sampler.o $(BUILD)/prefix_cache.o $(BUILD)/http_server.o $(BUILD)/ernie55_kv.o $(BUILD)/ernie55_photon.o $(BUILD)/ernie55_engine.o $(BUILD)/fullbox_shared_expert.o $(BUILD)/fullbox_attn_offload.o $(BUILD)/fullbox_routed_moe.o $(BUILD)/ernie55_scheduler.o $(BUILD)/tool_calls.o
RT_HDRS   := src/hrx_ctx.hpp src/safetensors.hpp src/ernie55_config.hpp src/ernie55_weights.hpp src/ernie55_kv.hpp src/ernie55_engine.hpp src/ernie55_scheduler.hpp src/sampler.hpp src/prefix_cache.hpp src/fullbox_shared_expert.hpp src/fullbox_attn_offload.hpp src/fullbox_routed_moe.hpp src/fullbox_routed_partition.hpp src/dual_sam.hpp src/tool_calls.hpp src/unicode_tables.inc src/serve_metrics.hpp

.PHONY: all clean kernels tests

all: kernels tests

kernels: $(BUILD)/ernie_ops_basic.hsaco $(BUILD)/ernie_ops_glue.hsaco $(BUILD)/ernie_ops_attn_moe.hsaco $(BUILD)/ernie_ops_misc.hsaco $(BUILD)/ernie_ops_attn_helpers.hsaco $(BUILD)/ernie_mhc_prod.hsaco $(BUILD)/htr_k5_prod.hsaco $(BUILD)/htr_k5_splitk.hsaco $(BUILD)/ernie_hca_attn_gfx1151.hsaco $(BUILD)/ernie_dsa_prod.hsaco $(BUILD)/htr_k3_k2_moe_prod.hsaco $(BUILD)/ernie_ops_dspark.hsaco $(BUILD)/ernie_ops_bf16_mt.hsaco $(BUILD)/ernie_ops_moe_dedup.hsaco $(BUILD)/ernie_ops_moe_dedup8.hsaco $(BUILD)/ernie_ops_moe_dedup16.hsaco $(BUILD)/ernie_ops_moe_wmma16.hsaco $(BUILD)/ernie_ops_moe_v22.hsaco $(BUILD)/ernie_ops_moe_k2_v23.hsaco $(BUILD)/htr_k5_splitk_v22.hsaco $(BUILD)/ernie_ops_router_v21.hsaco $(BUILD)/ernie_mhc_v21.hsaco $(BUILD)/ernie_hca_s1_v21.hsaco $(BUILD)/ernie_ops_sparse_filter.hsaco $(BUILD)/ernie_ops_c128_indexer.hsaco $(BUILD)/ernie_ops_bf16_wmma.hsaco $(BUILD)/ernie_ops_bf16_wmma_v2.hsaco $(BUILD)/ernie_ops_vha_wmma.hsaco $(BUILD)/ernie_ops_mhc_prefill.hsaco $(BUILD)/ernie_ops_fullbox_k128.hsaco $(BUILD)/ernie_ops_fullbox_attn.hsaco $(BUILD)/ernie_ops_p12.hsaco $(BUILD)/ernie_dsa_f16_p12.hsaco $(BUILD)/ernie_ops_fullbox_routed.hsaco $(BUILD)/ernie_hca_f16_p13.hsaco $(BUILD)/ernie_dsa_idx_p13.hsaco $(BUILD)/ernie_mhc_fused_p14.hsaco $(BUILD)/ernie_ops_p15a.hsaco $(BUILD)/ernie_ops_p16_iu8.hsaco $(BUILD)/ernie_hca_p17.hsaco $(BUILD)/ernie_ops_p18_woa8g.hsaco $(BUILD)/ernie_ops_p19_dsa.hsaco $(BUILD)/ernie_ops_p21_moe_t64.hsaco $(BUILD)/ernie_ops_p22_topk.hsaco $(BUILD)/ernie_dsa_f16_p23.hsaco $(BUILD)/ernie_dsa_idx_p27.hsaco $(BUILD)/ernie_ops_p28_moe_iu8.hsaco $(BUILD)/ernie_ops_p29_dspark.hsaco $(BUILD)/ernie_ops_p30_moe_v2.hsaco $(BUILD)/ernie_hca_p31.hsaco $(BUILD)/ernie_ops_p33_moe.hsaco $(BUILD)/ernie_dsa_idx_p35.hsaco $(BUILD)/ernie_mhc_fused_v24.hsaco $(BUILD)/ernie_hca_v24.hsaco $(BUILD)/ernie_dsa_f16_v24.hsaco $(BUILD)/ernie_ops_db32k_v25.hsaco $(BUILD)/ernie_ops_dec_v28.hsaco

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp $(RT_HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.hsaco: kernels/%.loom | $(BUILD)
	$(LOOM_COMP) --target=amdgpu:gfx1151 --format=amdgpu-hsaco $< --output=$@

$(BUILD)/test_hrx_loom_k5: tests/test_hrx_loom_k5.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_ernie55_loader: tests/test_ernie55_loader.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_ernie_ops_glue: tests/test_ernie_ops_glue.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_ernie_ops_misc: tests/test_ernie_ops_misc.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_http_server: tests/test_http_server.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_dequant_parity: tests/test_dequant_parity.cpp $(BUILD)/ernie55_kv.o $(BUILD)/safetensors.o $(BUILD)/hrx_ctx.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/ernie55_kv.o $(BUILD)/safetensors.o $(BUILD)/hrx_ctx.o $(LDFLAGS) -o $@

$(BUILD)/test_tokenizer: tests/test_tokenizer.cpp $(BUILD)/tokenizer.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/tokenizer.o -o $@

$(BUILD)/test_tool_calls: tests/test_tool_calls.cpp $(BUILD)/tokenizer.o $(BUILD)/tool_calls.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/tokenizer.o $(BUILD)/tool_calls.o -o $@

$(BUILD)/test_ernie_ops_attn_moe: tests/test_ernie_ops_attn_moe.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

tests: $(BUILD)/test_hrx_loom_k5 $(BUILD)/test_ernie55_loader $(BUILD)/test_ernie_ops_glue $(BUILD)/test_ernie_ops_attn_moe

clean:
	rm -rf $(BUILD)

$(BUILD)/htr-loom-serve: src/main.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_batch_shootout: src/test_batch_shootout.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_dspark_e2e: src/test_dspark_e2e.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_longctx_prefill: src/test_longctx_prefill.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_prob_dspark: tests/test_prob_dspark.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_prefix_cache: tests/test_prefix_cache.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_fullbox_partition: tests/test_fullbox_partition.cpp src/fullbox_routed_partition.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@
