ARG OPENCADC_PYTHON_VERSION=3.12
FROM opencadc/matplotlib:${OPENCADC_PYTHON_VERSION}-slim AS builder
ARG OPENCADC_PYTHON_VERSION

RUN apt-get update --no-install-recommends && \
    apt-get install -y build-essential busybox bzip2 curl git libcfitsio-bin && \
    rm -rf /var/lib/apt/lists/ /tmp/* /var/tmp/*

WORKDIR /usr/src/app
ADD https://rclone.org/install.sh /usr/src/app
RUN chmod 755 /usr/src/app/install.sh && /bin/bash -c "/usr/src/app/install.sh"

ARG OPENCADC_BRANCH=main
ARG OPENCADC_REPO=opencadc-metadata-curation

RUN pip install git+https://github.com/${OPENCADC_REPO}/caom2pipe@${OPENCADC_BRANCH}#egg=caom2pipe

RUN pip install git+https://github.com/${OPENCADC_REPO}/possum2caom2@${OPENCADC_BRANCH}#egg=possum2caom2

# plane_metadata_compute_augmentation runs caom2-validator --compute.
# The caom2 Gradle wrapper is 6.8.3, which needs JDK 11.
# cadc-wcs unpacks its own libwcs.so.8.4, built against glibc >= 2.38.
# Rebuild wcslib 8.4 here and replace that file so it links this image's glibc.
ARG CAOM2_BRANCH=main
RUN arch="$(dpkg --print-architecture)" && \
    case "$arch" in \
      amd64) jarch=x64; earch=x86_64 ;; \
      arm64) jarch=aarch64; earch=aarch64 ;; \
      *) echo "unsupported architecture ${arch}" && exit 1 ;; \
    esac && \
    curl -fsSL -o /tmp/jdk11.tar.gz \
      "https://api.adoptium.net/v3/binary/latest/11/ga/linux/${jarch}/jdk/hotspot/normal/eclipse?project=jdk" && \
    mkdir -p /opt/jdk-11 && \
    tar -xzf /tmp/jdk11.tar.gz -C /opt/jdk-11 --strip-components=1 && \
    rm /tmp/jdk11.tar.gz && \
    git clone --depth 1 --branch ${CAOM2_BRANCH} https://github.com/opencadc/caom2.git /tmp/caom2 && \
    cd /tmp/caom2/caom2-validator && \
    JAVA_HOME=/opt/jdk-11 PATH=/opt/jdk-11/bin:$PATH ../gradlew --no-daemon installDist && \
    mkdir -p /opt/caom2-validator && \
    cp -a build/install/caom2-validator/. /opt/caom2-validator/ && \
    ln -s /opt/caom2-validator/bin/caom2-validator /usr/local/bin/caom2-validator && \
    cd / && \
    rm -rf /tmp/caom2 /root/.gradle && \
    curl -fsSL -o /tmp/wcslib-8.4.tar.bz2 \
      https://www.atnf.csiro.au/computing/software/wcs/wcslib-releases/wcslib-8.4.tar.bz2 && \
    tar -xjf /tmp/wcslib-8.4.tar.bz2 -C /tmp && \
    cd /tmp/wcslib-8.4 && \
    ./configure --prefix=/usr/local --without-cfitsio --without-pgplot && \
    make -j"$(nproc)" && \
    make install && \
    mkdir -p /tmp/wcsjar/linux/${earch} && \
    cp -L /usr/local/lib/libwcs.so.8.4 /tmp/wcsjar/linux/${earch}/libwcs.so.8.4 && \
    /opt/jdk-11/bin/jar uf /opt/caom2-validator/lib/cadc-wcs-*.jar \
      -C /tmp/wcsjar linux/${earch}/libwcs.so.8.4 && \
    cd / && \
    rm -rf /tmp/wcslib-8.4 /tmp/wcslib-8.4.tar.bz2 /tmp/wcsjar && \
    python3 - <<'PY'
from pathlib import Path
config_fqn = Path("/usr/local/.config/config.yml")
text = config_fqn.read_text()
if "lookup:\n" not in text:
    raise SystemExit("lookup section missing from /usr/local/.config/config.yml")
if "caom2_validator_fqn:" not in text:
    text = text.replace(
        "lookup:\n",
        "lookup:\n  caom2_validator_fqn: /usr/local/bin/caom2-validator\n",
        1,
    )
    config_fqn.write_text(text)
PY

ENV JAVA_HOME=/opt/jdk-11
ENV PATH=/opt/jdk-11/bin:${PATH}

RUN useradd --create-home --shell /bin/bash cadcops
USER cadcops

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]

