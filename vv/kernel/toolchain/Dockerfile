# The kernel track's toolchain, built once from Debian's archive at one instant and kept on the
# owner's runner by digest (its local registry). Every package the kernel workflows install in a
# Debian container is here, so a job on that runner installs nothing; elsewhere, and on a miss,
# the jobs install the same list from the same snapshot themselves.
# No kernel source and nothing built from it is in this image.
FROM debian@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
ARG DEBIAN_SNAPSHOT
RUN set -eu; \
    rm -f /etc/apt/sources.list.d/*; \
    echo "deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/$DEBIAN_SNAPSHOT trixie main" > /etc/apt/sources.list; \
    apt-get -o Acquire::Check-Valid-Until=false -o Acquire::Retries=5 update; \
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
      b3sum bc bison ca-certificates clang cpio curl flex gh git kmod libc6-dev libelf-dev libssl-dev \
      lld llvm make perl python3 tar xz-utils zstd; \
    rm -rf /var/lib/apt/lists/*; \
    echo "$DEBIAN_SNAPSHOT" > /etc/hologram-toolchain
