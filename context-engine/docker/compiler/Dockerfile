FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ make \
    default-jdk-headless \
    golang-go \
    rustc \
    nodejs npm \
    php-cli \
    ruby \
    mono-mcs \
    ca-certificates \
    && npm install -g typescript \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /work
CMD ["true"]
