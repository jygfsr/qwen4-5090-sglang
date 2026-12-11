# lmsysorg/sglang:qwen4 (Qwen4 day-0 branch, snapshot cd1dc28) plus open upstream PRs:
#   #55246 [Perf] [NVIDIA] qwen4: Speed up single-request NVFP4 decode on SM120   (head 0b4adf2d1)
#   #55317 [Perf] startup: parallel shard reads, persistent compile caches, slimmer Qwen4 weight load (head 3c48f735d)
# Build: docker build --build-arg WITH_55317=1 -t sglang-qwen4:p2 .   (WITH_55317=0 -> :p1, #55246 only)
FROM lmsysorg/sglang:qwen4
ARG WITH_55317=1
COPY patches/55246.diff patches/55317.diff /patches/
RUN cd /sgl-workspace/sglang && git apply /patches/55246.diff && \
    if [ "$WITH_55317" = "1" ]; then \
      (git apply --reject /patches/55317.diff || true) && \
      test "$(find . -name '*.rej' | tr '\n' ' ')" = "./python/sglang/srt/environ.py.rej " && rm python/sglang/srt/environ.py.rej && \
      sed -i 's/^    SGLANG_USE_SGL_FA3_KERNEL = EnvBool(True)$/&\n    # The launcher reads a local checkpoint into the page cache in the background\n    # while the server imports and resolves arguments.\n    SGLANG_DISABLE_CHECKPOINT_WARMUP = EnvBool(False)/' python/sglang/srt/environ.py && \
      grep -q SGLANG_DISABLE_CHECKPOINT_WARMUP python/sglang/srt/environ.py; \
    fi && python -c "import sglang.srt.environ, sglang.launch_server" && git -c user.name=build -c user.email=build@localhost commit -qam "local: upstream PRs" && git log --oneline | head -2
