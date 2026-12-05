# Codebase Map

Generated: 2026-09-23T06:54:02Z | Files: 500 | Described: 0/500
<!-- gsd:codebase-meta {"generatedAt":"2026-09-23T06:54:02Z","fingerprint":"e882366f87efc81ce383e6c0994ae0aae7762d66","fileCount":500,"truncated":true} -->
Note: Truncated to first 500 files. Run with higher --max-files to include all.

### (root)/
- `.dockerignore`
- `.editorconfig`
- `.gitignore`
- `.isort.cfg`
- `.pre-commit-config.yaml`
- `LICENSE`
- `pyproject_rocm.toml`
- `pyproject_xpu.toml`
- `pyproject.toml`
- `README.md`

### .github/
- `.github/CI_PERMISSIONS.json`
- `.github/CODEOWNERS`
- `.github/pull_request_template.md`
- `.github/update_ci_permission.py`

### .github/ISSUE_TEMPLATE/
- `.github/ISSUE_TEMPLATE/1-bug-report.yaml`
- `.github/ISSUE_TEMPLATE/2-feature-request.yaml`

### .github/actions/omni-cleanup-host/
- `.github/actions/omni-cleanup-host/action.yaml`

### .github/actions/omni-post-stage/
- `.github/actions/omni-post-stage/action.yaml`

### .github/actions/omni-save-cache/
- `.github/actions/omni-save-cache/action.yaml`

### .github/actions/omni-setup/
- `.github/actions/omni-setup/action.yaml`

### .github/scripts/
- *(21 files: 18 .sh, 3 .py)*

### .github/workflows/
- `.github/workflows/cancel-pr-workflow-on-merge.yaml`
- `.github/workflows/cleanup-pr-ci-home-on-close.yaml`
- `.github/workflows/docs-check.yaml`
- `.github/workflows/lint.yaml`
- `.github/workflows/omni-ci.yaml`
- `.github/workflows/publish-docs.yaml`
- `.github/workflows/slash-command-handler.yml`
- `.github/workflows/test-asr-ci.yaml`
- `.github/workflows/test-layout.yaml`
- `.github/workflows/test-qwen3-omni-ci.yaml`
- `.github/workflows/test-tts-ci.yaml`
- `.github/workflows/test.yaml`

### benchmarks/
- `benchmarks/.gitignore`
- `benchmarks/README.md`
- `benchmarks/runtime_metrics.py`

### benchmarks/benchmarker/
- `benchmarks/benchmarker/data.py`
- `benchmarks/benchmarker/runner.py`
- `benchmarks/benchmarker/utils.py`

### benchmarks/dataset/
- `benchmarks/dataset/mmar.py`
- `benchmarks/dataset/mmau.py`
- `benchmarks/dataset/mmmu.py`
- `benchmarks/dataset/mmsu.py`
- `benchmarks/dataset/prepare.py`
- `benchmarks/dataset/seedtts.py`
- `benchmarks/dataset/stt_benchmark.py`
- `benchmarks/dataset/videomme.py`

### benchmarks/eval/
- `benchmarks/eval/asr_profiling.py`
- `benchmarks/eval/bench_sweep.py`
- `benchmarks/eval/benchmark_asr_seedtts.py`
- `benchmarks/eval/benchmark_asr_stt_benchmark.py`
- `benchmarks/eval/benchmark_asr_transcribe_diarize.py`
- `benchmarks/eval/benchmark_omni_mmar.py`
- `benchmarks/eval/benchmark_omni_mmau.py`
- `benchmarks/eval/benchmark_omni_mmmu.py`
- `benchmarks/eval/benchmark_omni_mmsu.py`
- `benchmarks/eval/benchmark_omni_rollout_stress.py`
- `benchmarks/eval/benchmark_omni_seedtts.py`
- `benchmarks/eval/benchmark_omni_streaming_ttft.py`
- `benchmarks/eval/benchmark_omni_videoamme.py`
- `benchmarks/eval/benchmark_omni_videomme.py`
- `benchmarks/eval/benchmark_tts_seedtts.py`
- `benchmarks/eval/benchmark_tts_serving.py`

### benchmarks/metrics/
- `benchmarks/metrics/_format.py`
- `benchmarks/metrics/accuracy.py`
- `benchmarks/metrics/mmmu.py`
- `benchmarks/metrics/mmsu.py`
- `benchmarks/metrics/performance.py`
- `benchmarks/metrics/playback_continuity.py`
- `benchmarks/metrics/speaker_similarity_assets.py`
- `benchmarks/metrics/speaker_similarity.py`
- `benchmarks/metrics/transcribe_diarize_metrics.py`
- `benchmarks/metrics/utmos.py`
- `benchmarks/metrics/video.py`
- `benchmarks/metrics/wer.py`

### benchmarks/tasks/
- `benchmarks/tasks/asr.py`
- `benchmarks/tasks/audio_understanding.py`
- `benchmarks/tasks/transcribe_diarize.py`
- `benchmarks/tasks/tts.py`
- `benchmarks/tasks/video_understanding.py`
- `benchmarks/tasks/visual_understand.py`

### benchmarks/tts_serving/
- `benchmarks/tts_serving/__init__.py`
- `benchmarks/tts_serving/artifacts.py`
- `benchmarks/tts_serving/audio_validation.py`
- `benchmarks/tts_serving/batch_client.py`
- `benchmarks/tts_serving/Dockerfile`
- `benchmarks/tts_serving/error_contract.py`
- `benchmarks/tts_serving/http_client.py`
- `benchmarks/tts_serving/http_contracts.py`
- `benchmarks/tts_serving/metrics.py`
- `benchmarks/tts_serving/README.md`
- `benchmarks/tts_serving/report.py`
- `benchmarks/tts_serving/scenarios.py`
- `benchmarks/tts_serving/sdk_client.py`
- `benchmarks/tts_serving/spec.py`
- `benchmarks/tts_serving/text_corpus.py`
- `benchmarks/tts_serving/urls.py`
- `benchmarks/tts_serving/voice_client.py`
- `benchmarks/tts_serving/voice_contracts.py`
- `benchmarks/tts_serving/voice_upload_fixtures.py`
- `benchmarks/tts_serving/ws_client.py`

### benchmarks/tts_serving/examples/
- `benchmarks/tts_serving/examples/stress.json`

### docker/
- `docker/Dockerfile`
- `docker/rocm.Dockerfile`
- `docker/xpu.Dockerfile`

### docs/
- `docs/.gitignore`
- `docs/conf.py`
- `docs/deploy.py`
- `docs/index.rst`
- `docs/Makefile`
- `docs/README.md`
- `docs/requirements.txt`
- `docs/serve.sh`

### docs/_static/audio/
- `docs/_static/audio/control-tokens-test1.wav`
- `docs/_static/audio/control-tokens-test2.wav`
- `docs/_static/audio/control-tokens-test3.wav`
- `docs/_static/audio/control-tokens-test4.wav`
- `docs/_static/audio/control-tokens-test5.wav`
- `docs/_static/audio/female-voice.wav`
- `docs/_static/audio/gaokao-listening.wav`
- `docs/_static/audio/higgs-1.wav`
- `docs/_static/audio/higgs-2.wav`
- `docs/_static/audio/higgs-4.wav`
- `docs/_static/audio/male-voice.wav`
- `docs/_static/audio/ming-omni-intro.wav`
- `docs/_static/audio/ref_voice.wav`

### docs/_static/css/
- `docs/_static/css/custom_log.css`
- `docs/_static/css/readthedocs.css`

### docs/_static/js/
- `docs/_static/js/ming_omni_server_generator.js`
- `docs/_static/js/qwen3_omni_server_generator.js`

### docs/basic_usage/
- `docs/basic_usage/audio_translations.md`
- `docs/basic_usage/mps_dp.md`
- `docs/basic_usage/omni_router.md`
- `docs/basic_usage/process_topology_migration.md`
- `docs/basic_usage/qwen3_omni.md`
- `docs/basic_usage/tts_process_topology.md`
- `docs/basic_usage/tts.md`

### docs/benchmarks/
- `docs/benchmarks/relay.md`

### docs/cookbook/
- `docs/cookbook/arkasr.md`
- `docs/cookbook/dots_tts.md`
- `docs/cookbook/fishaudio_s2_pro.md`
- `docs/cookbook/fun_asr.md`
- `docs/cookbook/fun_cosyvoice3.md`
- `docs/cookbook/higgs_tts.md`
- `docs/cookbook/llada2_uni.md`
- `docs/cookbook/ming_omni.md`
- `docs/cookbook/ming_tts.md`
- `docs/cookbook/minimax_music3.md`
- `docs/cookbook/moss_transcribe_diarize.md`
- `docs/cookbook/moss_tts_local.md`
- `docs/cookbook/moss_tts.md`
- `docs/cookbook/qwen3_asr.md`
- `docs/cookbook/qwen3_omni.md`
- `docs/cookbook/qwen3_tts.md`
- `docs/cookbook/voxtral_tts.md`
- `docs/cookbook/whisper_asr.md`
- `docs/cookbook/zonos2.md`

### docs/design/
- `docs/design/gpu_radix_hash.md`
- `docs/design/refactor_rfc.md`

### docs/developer_reference/
- `docs/developer_reference/adding_parameters.md`
- `docs/developer_reference/apiserver_design.md`
- `docs/developer_reference/communication.md`
- `docs/developer_reference/config.md`
- `docs/developer_reference/main.md`
- `docs/developer_reference/pipeline.md`
- `docs/developer_reference/profiler.md`
- `docs/developer_reference/qwen3_asr_concurrency_profile.md`
- `docs/developer_reference/reference_encode_service.md`
- `docs/developer_reference/rl_admin_control.md`
- `docs/developer_reference/tts_model_integration.md`

### docs/get_started/
- `docs/get_started/apiserver_quickstart.md`
- `docs/get_started/installation_xpu.md`
- `docs/get_started/installation.md`

### examples/
- `examples/_omni_launcher.py`
- `examples/README.md`
- `examples/run_ming_omni_server.py`
- `examples/run_ming_omni_speech_server.py`
- `examples/run_ming_omni_speech.py`
- `examples/run_ming_omni_text_first.py`
- `examples/run_omni.py`
- `examples/run_qwen3_omni_server.py`
- `examples/run_qwen3_omni_speech_server.py`
- `examples/run_qwen3_omni_speech.py`

### examples/configs/
- *(28 files: 28 .yaml)*

### examples/launchers/
- `examples/launchers/__init__.py`
- `examples/launchers/_common.py`
- `examples/launchers/ming_omni.py`
- `examples/launchers/qwen3_omni.py`

### examples/mps_dp/
- `examples/mps_dp/autodp.sh`
- `examples/mps_dp/config.py`
- `examples/mps_dp/launch.sh`

### examples/mps_dp/configs/
- `examples/mps_dp/configs/fun_asr_h100_dp2.yaml`
- `examples/mps_dp/configs/higgs_h100_dp3.yaml`
- `examples/mps_dp/configs/higgs_h200_dp8.yaml`
- `examples/mps_dp/configs/moss_delay_h100_dp2.yaml`
- `examples/mps_dp/configs/moss_local_h100_dp2.yaml`
- `examples/mps_dp/configs/moss_td_h100_dp2.yaml`
- `examples/mps_dp/configs/qwen3_asr_h100_dp2.yaml`
- `examples/mps_dp/configs/whisper_h100_dp2.yaml`

### playground/
- `playground/__init__.py`
- `playground/http_utils.py`
- `playground/README.md`

### playground/gradio/
- `playground/gradio/app.py`
- `playground/gradio/start.sh`

### playground/higgs/
- `playground/higgs/__init__.py`
- `playground/higgs/app.py`
- `playground/higgs/start.sh`

### playground/higgs/frontend/
- `playground/higgs/frontend/app.js`
- `playground/higgs/frontend/index.html`
- `playground/higgs/frontend/styles.css`

### playground/qwen-omni/
- `playground/qwen-omni/app.py`
- `playground/qwen-omni/start.sh`

### playground/qwen-omni/frontend/
- `playground/qwen-omni/frontend/app.js`
- `playground/qwen-omni/frontend/index.html`
- `playground/qwen-omni/frontend/styles.css`

### playground/qwen-omni/realtime/
- `playground/qwen-omni/realtime/app.js`
- `playground/qwen-omni/realtime/index.html`
- `playground/qwen-omni/realtime/playback.js`
- `playground/qwen-omni/realtime/playback.test.js`
- `playground/qwen-omni/realtime/README.md`
- `playground/qwen-omni/realtime/styles.css`

### playground/s2pro/
- `playground/s2pro/api_client.py`
- `playground/s2pro/app.py`
- `playground/s2pro/artifacts.py`
- `playground/s2pro/audio_stream.py`
- `playground/s2pro/models.py`
- `playground/s2pro/start.sh`
- `playground/s2pro/ui.py`

### scripts/ci/utils/
- `scripts/ci/utils/slash_command_handler.py`

### scripts/xpu/
- `scripts/xpu/install_xpu.sh`

### sglang_omni/
- `sglang_omni/__init__.py`
- `sglang_omni/admission.py`

### sglang_omni/cli/
- `sglang_omni/cli/__init__.py`
- `sglang_omni/cli/__main__.py`
- `sglang_omni/cli/check_gpu.py`
- `sglang_omni/cli/config.py`
- `sglang_omni/cli/serve.py`
- `sglang_omni/cli/sglang_backend.py`

### sglang_omni/client/
- `sglang_omni/client/__init__.py`
- `sglang_omni/client/audio.py`
- `sglang_omni/client/client.py`
- `sglang_omni/client/types.py`

### sglang_omni/comm/
- `sglang_omni/comm/__init__.py`
- `sglang_omni/comm/data_ref.py`
- `sglang_omni/comm/engine.py`
- `sglang_omni/comm/kv_transfer.py`
- `sglang_omni/comm/router.py`
- `sglang_omni/comm/stage_io.py`

### sglang_omni/config/
- `sglang_omni/config/__init__.py`
- `sglang_omni/config/compat.py`
- `sglang_omni/config/manager.py`
- `sglang_omni/config/patch.py`
- `sglang_omni/config/path.py`
- `sglang_omni/config/placement.py`
- `sglang_omni/config/provenance.py`
- `sglang_omni/config/resolver.py`
- `sglang_omni/config/runtime.py`
- `sglang_omni/config/schema.py`
- `sglang_omni/config/sources.py`
- `sglang_omni/config/topology.py`

### sglang_omni/diagnostics/
- `sglang_omni/diagnostics/__init__.py`
- `sglang_omni/diagnostics/gpu.py`

### sglang_omni/http/
- `sglang_omni/http/__init__.py`
- `sglang_omni/http/admin_auth.py`
- `sglang_omni/http/favicon.py`

### sglang_omni/model_runner/
- `sglang_omni/model_runner/__init__.py`
- `sglang_omni/model_runner/_hidden_capture.py`
- `sglang_omni/model_runner/base.py`
- `sglang_omni/model_runner/ming_thinker_model_runner.py`
- `sglang_omni/model_runner/model_worker.py`
- `sglang_omni/model_runner/prefill_inputs.py`
- `sglang_omni/model_runner/sglang_execution.py`
- `sglang_omni/model_runner/sglang_model_runner.py`
- `sglang_omni/model_runner/thinker_model_runner.py`
- `sglang_omni/model_runner/weight_checker.py`

### sglang_omni/models/
- `sglang_omni/models/__init__.py`

### sglang_omni/models/arkasr/
- `sglang_omni/models/arkasr/__init__.py`
- `sglang_omni/models/arkasr/audio_lengths.py`
- `sglang_omni/models/arkasr/audio_tower.py`
- `sglang_omni/models/arkasr/config.py`
- `sglang_omni/models/arkasr/configuration_arkasr.py`
- `sglang_omni/models/arkasr/encoder_service.py`
- `sglang_omni/models/arkasr/engine_builder.py`
- `sglang_omni/models/arkasr/request_builders.py`
- `sglang_omni/models/arkasr/sglang_model.py`
- `sglang_omni/models/arkasr/stages.py`

### sglang_omni/models/audar_tts/
- `sglang_omni/models/audar_tts/__init__.py`
- `sglang_omni/models/audar_tts/config.py`
- `sglang_omni/models/audar_tts/payload_types.py`
- `sglang_omni/models/audar_tts/protocol.py`
- `sglang_omni/models/audar_tts/README.md`
- `sglang_omni/models/audar_tts/request_builders.py`
- `sglang_omni/models/audar_tts/stages.py`

### sglang_omni/models/dots_tts/
- `sglang_omni/models/dots_tts/__init__.py`
- `sglang_omni/models/dots_tts/codec.py`
- `sglang_omni/models/dots_tts/config.py`
- `sglang_omni/models/dots_tts/engine_builder.py`
- `sglang_omni/models/dots_tts/flow_head.py`
- `sglang_omni/models/dots_tts/hf_config.py`
- `sglang_omni/models/dots_tts/model_runner.py`
- `sglang_omni/models/dots_tts/payload_types.py`
- `sglang_omni/models/dots_tts/request_builders.py`
- `sglang_omni/models/dots_tts/sglang_model.py`
- `sglang_omni/models/dots_tts/stages.py`
- `sglang_omni/models/dots_tts/tail.py`
- `sglang_omni/models/dots_tts/vocoder_slot_pool.py`
- `sglang_omni/models/dots_tts/vocoder.py`

### sglang_omni/models/fishaudio_s2_pro/
- `sglang_omni/models/fishaudio_s2_pro/__init__.py`
- `sglang_omni/models/fishaudio_s2_pro/bootstrap.py`
- `sglang_omni/models/fishaudio_s2_pro/config.py`
- `sglang_omni/models/fishaudio_s2_pro/engine_builder.py`
- `sglang_omni/models/fishaudio_s2_pro/model_runner.py`
- `sglang_omni/models/fishaudio_s2_pro/payload_types.py`
- `sglang_omni/models/fishaudio_s2_pro/README.md`
- `sglang_omni/models/fishaudio_s2_pro/request_builders.py`
- `sglang_omni/models/fishaudio_s2_pro/routing.py`
- `sglang_omni/models/fishaudio_s2_pro/sglang_model.py`
- `sglang_omni/models/fishaudio_s2_pro/stages.py`
- `sglang_omni/models/fishaudio_s2_pro/streaming_vocoder.py`
- `sglang_omni/models/fishaudio_s2_pro/tokenizer.py`

### sglang_omni/models/fishaudio_s2_pro/fish_speech/
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/__init__.py`
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/tokenizer.py`

### sglang_omni/models/fishaudio_s2_pro/fish_speech/configs/
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/configs/modded_dac_vq.yaml`

### sglang_omni/models/fishaudio_s2_pro/fish_speech/models/
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/__init__.py`

### sglang_omni/models/fishaudio_s2_pro/fish_speech/models/dac/
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/dac/__init__.py`
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/dac/modded_dac.py`
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/dac/rvq.py`

### sglang_omni/models/fishaudio_s2_pro/fish_speech/models/kernels/
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/kernels/__init__.py`

### sglang_omni/models/fishaudio_s2_pro/fish_speech/models/text2semantic/
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/text2semantic/__init__.py`
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/text2semantic/audio_decoder.py`
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/text2semantic/configuration.py`
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/models/text2semantic/utils.py`

### sglang_omni/models/fishaudio_s2_pro/fish_speech/utils/
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/utils/__init__.py`
- `sglang_omni/models/fishaudio_s2_pro/fish_speech/utils/logger.py`

### sglang_omni/models/fun_asr/
- `sglang_omni/models/fun_asr/__init__.py`
- `sglang_omni/models/fun_asr/config.py`
- `sglang_omni/models/fun_asr/configuration_fun_asr.py`
- `sglang_omni/models/fun_asr/encoder_cuda_graph.py`
- `sglang_omni/models/fun_asr/encoder_service.py`
- `sglang_omni/models/fun_asr/engine_builder.py`
- `sglang_omni/models/fun_asr/request_builders.py`
- `sglang_omni/models/fun_asr/sglang_model.py`
- `sglang_omni/models/fun_asr/stages.py`

### sglang_omni/models/fun_asr/tool_funcs/
- `sglang_omni/models/fun_asr/tool_funcs/__init__.py`
- `sglang_omni/models/fun_asr/tool_funcs/audio_lengths.py`

### sglang_omni/models/fun_cosyvoice3/
- `sglang_omni/models/fun_cosyvoice3/__init__.py`
- `sglang_omni/models/fun_cosyvoice3/config.py`
- `sglang_omni/models/fun_cosyvoice3/engine_builder.py`
- `sglang_omni/models/fun_cosyvoice3/model_runner.py`
- `sglang_omni/models/fun_cosyvoice3/payload_types.py`
- `sglang_omni/models/fun_cosyvoice3/request_builders.py`
- `sglang_omni/models/fun_cosyvoice3/sglang_model.py`
- `sglang_omni/models/fun_cosyvoice3/stages.py`
- `sglang_omni/models/fun_cosyvoice3/utils.py`

### sglang_omni/models/higgs_tts/
- `sglang_omni/models/higgs_tts/__init__.py`
- `sglang_omni/models/higgs_tts/audio_codec.py`
- `sglang_omni/models/higgs_tts/config.py`
- `sglang_omni/models/higgs_tts/engine_builder.py`
- `sglang_omni/models/higgs_tts/hf_config.py`
- `sglang_omni/models/higgs_tts/model_runner.py`
- `sglang_omni/models/higgs_tts/model.py`
- `sglang_omni/models/higgs_tts/modeling.py`
- `sglang_omni/models/higgs_tts/payload_types.py`
- `sglang_omni/models/higgs_tts/request_builders.py`
- `sglang_omni/models/higgs_tts/rollout_trace.py`
- `sglang_omni/models/higgs_tts/sampler.py`
- `sglang_omni/models/higgs_tts/stages.py`
- `sglang_omni/models/higgs_tts/text_tokenizer.py`
- `sglang_omni/models/higgs_tts/utils.py`
- `sglang_omni/models/higgs_tts/vocoder_scheduler.py`
- `sglang_omni/models/higgs_tts/weight_loader.py`

### sglang_omni/models/higgs_tts/configs/
- `sglang_omni/models/higgs_tts/configs/higgs_audio_v2_tokenizer.json`

### sglang_omni/models/llada2_uni/
- `sglang_omni/models/llada2_uni/__init__.py`
- `sglang_omni/models/llada2_uni/bootstrap.py`
- `sglang_omni/models/llada2_uni/config.py`
- `sglang_omni/models/llada2_uni/merge.py`
- `sglang_omni/models/llada2_uni/payload_types.py`
- `sglang_omni/models/llada2_uni/request_builders.py`
- `sglang_omni/models/llada2_uni/stages.py`

### sglang_omni/models/llada2_uni/components/
- `sglang_omni/models/llada2_uni/components/__init__.py`
- `sglang_omni/models/llada2_uni/components/common.py`
- `sglang_omni/models/llada2_uni/components/image_encoder.py`
- `sglang_omni/models/llada2_uni/components/preprocessor.py`
- `sglang_omni/models/llada2_uni/components/thinker.py`

### sglang_omni/models/ming_omni/
- `sglang_omni/models/ming_omni/__init__.py`
- `sglang_omni/models/ming_omni/bootstrap.py`
- `sglang_omni/models/ming_omni/config.py`
- `sglang_omni/models/ming_omni/configuration.py`
- `sglang_omni/models/ming_omni/hf_config.py`
- `sglang_omni/models/ming_omni/io.py`
- `sglang_omni/models/ming_omni/registration.py`
- `sglang_omni/models/ming_omni/stages.py`
- `sglang_omni/models/ming_omni/thinker.py`
- `sglang_omni/models/ming_omni/tp_utils.py`

### sglang_omni/models/ming_omni/components/
- `sglang_omni/models/ming_omni/components/__init__.py`
- `sglang_omni/models/ming_omni/components/audio_encoder.py`
- `sglang_omni/models/ming_omni/components/common.py`
- `sglang_omni/models/ming_omni/components/image_encoder.py`
- `sglang_omni/models/ming_omni/components/preprocessor.py`
- `sglang_omni/models/ming_omni/components/projectors.py`
- `sglang_omni/models/ming_omni/components/streaming_detokenizer.py`
- `sglang_omni/models/ming_omni/components/streaming_segmenter.py`
- `sglang_omni/models/ming_omni/components/streaming_talker.py`
- `sglang_omni/models/ming_omni/components/streaming_text.py`
- `sglang_omni/models/ming_omni/components/talker_executor.py`
- `sglang_omni/models/ming_omni/components/vision_encoder.py`

### sglang_omni/models/ming_omni/pipeline/
- `sglang_omni/models/ming_omni/pipeline/__init__.py`
- `sglang_omni/models/ming_omni/pipeline/engine_io.py`
- `sglang_omni/models/ming_omni/pipeline/merge.py`
- `sglang_omni/models/ming_omni/pipeline/next_stage.py`
- `sglang_omni/models/ming_omni/pipeline/sampling.py`
- `sglang_omni/models/ming_omni/pipeline/stages.py`
- `sglang_omni/models/ming_omni/pipeline/state_io.py`
- `sglang_omni/models/ming_omni/pipeline/usage.py`

### sglang_omni/models/ming_omni/talker/
- `sglang_omni/models/ming_omni/talker/__init__.py`
- `sglang_omni/models/ming_omni/talker/configuration_bailing_talker.py`
- `sglang_omni/models/ming_omni/talker/modeling_ming_omni_talker.py`

### sglang_omni/models/ming_omni/talker/audio_vae/
- `sglang_omni/models/ming_omni/talker/audio_vae/__init__.py`
- `sglang_omni/models/ming_omni/talker/audio_vae/configuration_audio_vae.py`
- `sglang_omni/models/ming_omni/talker/audio_vae/istft.py`
- `sglang_omni/models/ming_omni/talker/audio_vae/modeling_audio_vae.py`
- `sglang_omni/models/ming_omni/talker/audio_vae/vae_modules.py`

### sglang_omni/models/ming_omni/talker/front/
- `sglang_omni/models/ming_omni/talker/front/__init__.py`
- `sglang_omni/models/ming_omni/talker/front/number_en.py`
- `sglang_omni/models/ming_omni/talker/front/text_segment_cut.py`
- `sglang_omni/models/ming_omni/talker/front/toolkit.py`

### sglang_omni/models/ming_omni/talker/talker_module/
- `sglang_omni/models/ming_omni/talker/talker_module/__init__.py`
- `sglang_omni/models/ming_omni/talker/talker_module/aggregator.py`
- `sglang_omni/models/ming_omni/talker/talker_module/cfm.py`
- `sglang_omni/models/ming_omni/talker/talker_module/dit.py`
- `sglang_omni/models/ming_omni/talker/talker_module/modules.py`

### sglang_omni/models/ming_tts/
- `sglang_omni/models/ming_tts/__init__.py`
- `sglang_omni/models/ming_tts/audio_config.py`
- `sglang_omni/models/ming_tts/audio_decode.py`
- `sglang_omni/models/ming_tts/config.py`
- `sglang_omni/models/ming_tts/engine_builder.py`
- `sglang_omni/models/ming_tts/engine_io.py`
- `sglang_omni/models/ming_tts/flow_matching.py`
- `sglang_omni/models/ming_tts/hf_config.py`
- `sglang_omni/models/ming_tts/model_runner.py`
- `sglang_omni/models/ming_tts/payload_types.py`
- `sglang_omni/models/ming_tts/prompt_builder.py`
- `sglang_omni/models/ming_tts/reference_encode.py`
- `sglang_omni/models/ming_tts/request_builders.py`
- `sglang_omni/models/ming_tts/sglang_model.py`
- `sglang_omni/models/ming_tts/stages.py`
- `sglang_omni/models/ming_tts/streaming_vocoder.py`
- `sglang_omni/models/ming_tts/tokenizer.py`
- `sglang_omni/models/ming_tts/weight_loading.py`

### sglang_omni/models/minimax_music3/
- `sglang_omni/models/minimax_music3/__init__.py`
- `sglang_omni/models/minimax_music3/acoustic.py`
- `sglang_omni/models/minimax_music3/checkpoint.py`
- `sglang_omni/models/minimax_music3/README.md`
