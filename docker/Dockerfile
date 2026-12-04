# nativeres-sdk: vitasdk + pspdev + Rust, everything the build needs (scripts/build.sh).
#
# Rust nightly is pinned because the Vita is a tier-3 target: its core library
# must be compiled from source with `-Z build-std`, which only nightly allows.
# Our own code is plain stable Rust; PC-side tests use the stable toolchain.
#
# Kept small: vitasdk's `minimal` variant (the toolchain and Sony's stubs, no
# ported libraries: our builds link only stubs) plus the one package we use,
# taihen; and everything added in ONE layer, so what it deletes (the pspdev
# archive, apt's lists, rustup's downloads, docs) never lands in the image (a
# file deleted in a later layer still takes its space in the earlier one).
FROM vitasdk/vitasdk:minimal

ARG RUST_NIGHTLY=nightly-2026-10-01
ENV PSPDEV=/usr/local/pspdev \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo
ENV PATH=/usr/local/cargo/bin:${PSPDEV}/bin:$PATH

RUN set -e; \
    apt-get update; \
    apt-get install -y --no-install-recommends curl ca-certificates gcc libc6-dev; \
    rm -rf /var/lib/apt/lists/*; \
    yes | vdpm install taihen > /dev/null; \
    rm -rf ${VITASDK}/var/cache/pacman/pkg/*; \
    curl -sSfL https://github.com/pspdev/pspdev/releases/latest/download/pspdev-ubuntu-latest-x86_64.tar.gz | tar -xz -C /usr/local/; \
    rm -rf ${PSPDEV}/share/doc ${PSPDEV}/share/man ${PSPDEV}/share/info; \
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable; \
    rustup toolchain install ${RUST_NIGHTLY} --profile minimal --component rust-src; \
    rm -rf ${RUSTUP_HOME}/downloads ${RUSTUP_HOME}/tmp ${CARGO_HOME}/registry; \
    echo "export PSPDEV=${PSPDEV}" > /etc/profile.d/vitasdk.sh; \
    echo 'export PATH=/usr/local/cargo/bin:$PSPDEV/bin:$PATH' >> /etc/profile.d/vitasdk.sh; \
    chmod -R a+w ${CARGO_HOME} ${RUSTUP_HOME}
