# Day 2 figure inventory

Doc: DL Workshop · Day 2 (https://claude.ai/artifact/TbyHw2ov5KRfQqbhFSN9dr). Every figure in the doc is a `<media>` (no real figure widgets remain; all embeds are 'Check yourself' quizzes, ignored). Block ids are the enclosing paragraph ids as printed in the outline (short form `.N` shares the tab's usual prefix `m9gj0njqk8m`). Scripts are in `figs/`. Matching: blob -> asset id -> sha256 -> file in png/ or /home/claude/up/.

Result: all media are scripted; none marked.

## S5 · Reading: sequences → attention (6a9ebce2-2af2)

Block id | media blob | figure | asset file | script
--- | --- | --- | --- | ---
.77931 | dc41d6b0 | Workshop map, sequences & text highlighted | s0_map_sequences.png | figs/s0_map_sequences.py
.79329 | edd3a96c | Hourly load, fixed lag window | s5_fixed_window.png | figs/s5_fixed_window.py
.80127 | dc4eb43d | Supervised outputs vs no-target tasks | s5_sequence_tasks.png | figs/s5_sequence_tasks.py
.80406 | 206c4b78 | Recurrent cell, loop and unrolled | s5_rnn_unrolled.png | figs/s5_rnn_unrolled.py
.81737 | 6c69e7f8 | Gradient scale vs distance (0.9 / 1.1) | s5_gradient_scale.png | figs/s5_gradient_scale.py
.82386 | 6c69e7f8 | Gradient scale (second use, same blob) | s5_gradient_scale.png | figs/s5_gradient_scale.py
.83276 | 23ca4eea | LSTM cell | s5_lstm.png | figs/s5_lstm.py
.83278 | 90c63c9a | GRU cell | s5_gru.png | figs/s5_gru.py
.84117 | fca822b2 | Encoder-decoder RNN, context c=h4 | s5_encoder_decoder.png | figs/s5_encoder_decoder.py
.84600 | 8ebe21f9 | Bahdanau attention, first output step | s5_bahdanau.png | figs/s5_bahdanau.py
.85804 | 88eae8ed | Attention weights heatmap (EN/DE) | s5_attention_heatmap.png | figs/s5_attention_heatmap.py
.87746 | 9e107728 | Mean vs Nadaraya-Watson (w=1, w~5) | s5_nadaraya_watson.png | figs/s5_nadaraya_watson.py
.87983 | 5c0dc2c9 | Scaled dot-product attention as matrices | s5_scaled_dot_product.png | figs/s5_scaled_dot_product.py
.88758 | d5938e57 | Max attention weight vs d_k, scaled/unscaled | s5_sqrt_dk.png | figs/s5_sqrt_dk.py
.89925 | e7b17c61 | Self-attention for query 'overturned' | s5_self_attention_query.png | figs/s5_self_attention_query.py
.90842 | 20b3b323 | Recurrence vs self-attention comparison | s5_recurrence_vs_attention.png | figs/s5_recurrence_vs_attention.py
.92140 | f6363836 | One transformer block, stacked N times | s5_transformer_block.png | figs/s5_transformer_block.py

## S6 · Transformers & LLMs (a7682745-789c)

Block id | media blob | figure | asset file | script
--- | --- | --- | --- | ---
.238528 | dc41d6b0 | Workshop map | s0_map_sequences.png | figs/s0_map_sequences.py
.218351 | fa025072 | Whole forward pass, four steps | s6_pipeline.png | figs/s6_pipeline.py
.219471 | 71b9b142 | Pipeline locator step 1 (tokenise) | s6_pipeline_step1.png | figs/s6_pipeline.py
.219561 | ef25d5d2 | Subword tokenisation example | s6_tokenise.png | figs/s6_tokenise.py
.221099 | 25731ac4 | Pipeline locator step 2 (embed) | s6_pipeline_step2.png | figs/s6_pipeline.py
.221190 | 5b9d2b56 | Embedding lookup, token by token (GIF) | s6_embedding_lookup.gif (+ -0..-4 PNG frames) | figs/s6_embedding_lookup.py
.222508 | 2ea91631 | Word2vec offsets | s6_word2vec_offsets.png | figs/s6_word2vec_offsets.py
.222510 | 4f7f6cd7 | Skip-gram in row form | s6_skipgram.png | figs/s6_skipgram.py
.228831 | aa5f9a5a | Pipeline with a batch | s6_batch_pipeline.png | figs/s6_batch_pipeline.py
.228833 | fe4bfd51 | Padding to b x n x d | s6_padding.png | figs/s6_padding.py
.229390 | 8c9ffc02 | Attention padding mask | s6_padding_mask.png | figs/s6_padding_mask.py
.231614 | 9a697762 | Pipeline locator step 3 (body) | s6_pipeline_step3.png | figs/s6_pipeline.py
.232522 | 4a0931a9 | Static vs contextual embeddings | s6_static_contextual.png | figs/s6_static_contextual.py
.232907 | de9dbd77 | Self-attention makes 'bank' contextual | s6_bank_attention.png | figs/s6_bank_attention.py
.234263 | 04044cb9 | Post-norm transformer block | s6_postnorm_block.png | figs/s6_postnorm_block.py
.214674 | 1e83dc30 | Pre-norm block (code version) | s6_prenorm_block.png | figs/s6_prenorm_block.py
.234562 | 24ffa67d | Seven matrix operations in a block (GIF) | s6_block_matmuls.gif (+ -0..-6 PNG frames) | figs/s6_block_matmuls.py
.235220 | 01087596 | Multi-head attention | s6_multihead.png | figs/s6_multihead.py
.214676 | 0f2e4891 | Cost per block vs n (code version); asset hash differs from current png, matched by name/alt | s6_cost_scaling.png | figs/s6_cost_scaling.py
.236331 | 30b9140b | Positional encoding E[ids]+P | s6_positional_add.png | figs/s6_positional_add.py
.237054 | 91a92bb8 | Clock analogy for PE (GIF) | s6_pe_clock.gif (+ -0..-10 PNG frames) | figs/s6_pe_clock.py
.237775 | 3a7a6c03 | Sinusoidal PE heat map | s6_sinusoidal_pe.png | figs/s6_sinusoidal_pe.py
.214678 | 2f2a5d33 | Post-norm block (code version) | s6_postnorm_block.png | figs/s6_postnorm_block.py
.222512 | 8c05c804 | Pipeline locator step 4 (head) | s6_pipeline_step4.png | figs/s6_pipeline.py
.216295 | 42af868f | Encoder vs decoder bodies (GIF) | s6_mask_in_body.gif (+ -0,-1 PNG) | figs/s6_mask_in_body.py
.216569 | cc0d8d41 | Encoder vs decoder attention masks | s6_causal_masks.png | figs/s6_causal_masks.py
.222698 | 07895c31 | Decoder block with cross-attention | s6_cross_attn_block.png | figs/s6_cross_attn_block.py
.222605 | 8c05c804 | Pipeline locator step 4 (second use) | s6_pipeline_step4.png | figs/s6_pipeline.py
.222700 | 451ff57b | Classification head | s6_head_classify.png | figs/s6_heads.py
.222950 | 7d6a89c8 | Next-token head | s6_head_next_token.png | figs/s6_heads.py
.223275 | e62df38d | Softmax at temperature 0.5/1/2 | s6_temperature.png | figs/s6_temperature.py
.223531 | 74cb0ed9 | Two stages: pretraining, fine-tuning | s6_two_stages.png | figs/s6_two_stages.py
.223823 | 251ed711 | Next-token prediction targets | s6_pretrain_next_token.png | figs/s6_pretrain_objectives.py
.224002 | 0c8af871 | Masked-token prediction | s6_pretrain_masked.png | figs/s6_pretrain_objectives.py
.224182 | 462ca0a5 | Perplexity vs loss | s6_perplexity.png | figs/s6_perplexity.py

## S6.1? Transformers practically (e9cfb522-16e1)

Block id | media blob | figure | asset file | script
--- | --- | --- | --- | ---
.15442 | dc41d6b0 | Workshop map | s0_map_sequences.png | figs/s0_map_sequences.py
.1160 | 693e4ca1 | Three families as attention masks | s61_family_masks.png | figs/s61_family_masks.py
m9gj0njqk8m.4291 | 9304896c | Memory to load weights vs GPUs | s61_memory_fit.png | figs/s61_memory_fit.py
m9gj0njqk8m.5586 | 3a078ad3 | GPT-2 small 124.4M params bar | s61_gpt2_params.png | figs/s61_gpt2_params.py
m9gj0njqk8m.7209 | 271ae17c | Two-stage workflow | s61_two_stage.png | figs/s61_two_stage.py
m9gj0njqk8m.9669 | 295692e5 | Four attention head patterns | s61_head_patterns.png | figs/s61_head_patterns.py
.12386 | eb3c348d | Rule-of-thumb decision path | s61_family_decision.png | figs/s61_family_decision.py

## S6.5 LLMs in practice (a8240f54-678e)

Block id | media blob | figure | asset file | script
--- | --- | --- | --- | ---
.22053 | dc41d6b0 | Workshop map | s0_map_sequences.png | figs/s0_map_sequences.py
m9gj0njqk8m.1955 | 10dc08ef | Three training stages | s65_post_training.png | figs/s65_post_training.py
m9gj0njqk8m.4377 | 354372cf | SFT loss mask on a chat example | s65_sft_mask.png | figs/s65_sft_mask.py
m9gj0njqk8m.8554 | 50c5aaed | Prompt / RAG / fine-tune decision | s65_decision.png | figs/s65_decision.py
m9gj0njqk8m.10725 | 3169810e | RAG in two lanes | s65_rag_pipeline.png | figs/s65_rag_pipeline.py
m9gj0njqk8m.10957 | b73e751a | Chunks in embedding space, k=3 | s65_retrieval.png | figs/s65_retrieval.py
m9gj0njqk8m.13707 | b9682704 | GPU memory: full FT vs LoRA vs QLoRA | s65_memory.png | figs/s65_memory.py
m9gj0njqk8m.14511 | ec004fda | LoRA as matrix equation | s65_lora.png | figs/s65_lora.py
m9gj0njqk8m.14753 | 41f9877f | LoRA forward pass | s65_lora_forward.png | figs/s65_lora_forward.py
m9gj0njqk8m.19646 | 65525fbe | 2x2 confusion matrix worked example | s65_confusion.png | figs/s65_confusion.py
m9gj0njqk8m.21107 | ad792c2c | Macro-F1 ladder | s65_f1_ladder.png | figs/s65_f1_ladder.py

## S6.? ViTs (9d964df1-be9d)

Block id | media blob | figure | asset file | script
--- | --- | --- | --- | ---
.9453 | dc41d6b0 | Workshop map | s0_map_sequences.png | figs/s0_map_sequences.py
m9gj0njqk8m.0 | 8b849014 | ViT patch pipeline | vit_patch_pipeline.png | figs/vit_patch_pipeline.py
m9gj0njqk8m.3675 | cf54aa16 | CNN vs ViT receptive field | vit_receptive_field.png | figs/vit_receptive_field.py
m9gj0njqk8m.4545 | bf4a8be2 | Patch embedding as strided conv | vit_patch_conv.png | figs/vit_patch_conv.py

## S7 · Your thesis (73c94566-6c84)

Block id | media blob | figure | asset file | script
--- | --- | --- | --- | ---
.110059 | dc41d6b0 | Workshop map | s0_map_sequences.png | figs/s0_map_sequences.py
.87370 | c4102686 | Which model to try first (decision tree) | s7_which_model.png | figs/s7_which_model.py
.91092 | d74a7449 | Thesis workflow, four stages | s7_workflow.png | figs/s7_workflow.py
.91301 | a7f16092 | Random split vs split by speaker | s7_split_by_speaker.png | figs/s7_split_by_speaker.py
.93122 | 1a6c5e11 | Seeds: XGBoost vs encoder macro-F1 | s7_seeds.png | figs/s7_seeds.py
.95709 | d0363b56 | 7B model memory vs 24 GB card | s7_memory_7b.png | figs/s7_memory_7b.py
.97961 | deff429a | Reliability diagram | s7_reliability.png | figs/s7_reliability.py
.99148 | a538ad67 | Softmax at T=1 and T=2 | s7_temperature.png | figs/s7_temperature.py
.100821 | bdee4f6c | Seed ensemble fanning out of range | s7_ensemble_ood.png | figs/s7_ensemble_ood.py
.101874 | 54d978cd | Split conformal in six steps | s7_conformal.png | figs/s7_conformal.py
.102056 | 4b957e13 | Calibration scores and q-hat | s7_conformal_scores.png | figs/s7_conformal_scores.py
.107619 | 3a9fedb6 | AI Act risk pyramid | s7_ai_act.png | figs/s7_ai_act.py

Total media: 86. Marked: 0.
