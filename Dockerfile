FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    python3 \
    python3-numpy \
    python3-yaml \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN cmake -S /app -B /app/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /app/build --parallel \
    && ctest --test-dir /app/build --output-on-failure

FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    libstdc++6 \
    python3 \
    python3-dotenv \
    python3-numpy \
    python3-yaml \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system hftsim \
    && useradd --system --gid hftsim --home-dir /app --shell /usr/sbin/nologin hftsim

WORKDIR /app
COPY --from=builder /app/build/hft_sim /app/build/hft_sim
COPY --from=builder /app/build/hft_bench /app/build/hft_bench
COPY configs/ /app/configs/
COPY db/ /app/db/
COPY research/ /app/research/
RUN mkdir -p /app/data/simulated \
    && chown -R root:hftsim /app \
    && chmod 0755 /app /app/build /app/build/hft_sim /app/build/hft_bench \
    && chmod -R a-w /app/configs /app/db /app/research \
    && chown -R hftsim:hftsim /app/data \
    && chmod 0750 /app/data /app/data/simulated

USER hftsim

ENTRYPOINT ["/app/build/hft_sim"]
CMD ["--config", "configs/sim_config.yaml"]
