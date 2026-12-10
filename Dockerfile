FROM images.opencadc.org/library/cadc-java:1

# cadc-java ends as the unprivileged opencadc user.
USER root

RUN dnf install -y https://dl.fedoraproject.org/pub/epel/epel-release-latest-10.noarch.rpm && \
    dnf install -y python3 python3-pip python3-devel gcc gcc-c++ git curl tar unzip cfitsio cfitsio-utils && \
    dnf clean all

# plane_metadata_compute_augmentation runs caom2-validator --compute.
# The caom2 Gradle wrapper is 6.8.3, which needs JDK 11.
# cadc-wcs 2.3.0 from Maven Central ships its native code. That jar runs
# on the glibc in this AlmaLinux 10 base image. cadc-erfa does the same.
ARG CAOM2_BRANCH=main
RUN arch="$(rpm --eval '%{_arch}')" && \
    case "$arch" in \
      x86_64) jarch=x64 ;; \
      aarch64) jarch=aarch64 ;; \
      *) echo "unsupported architecture ${arch}" && exit 1 ;; \
    esac && \
    curl -fsSL -o /tmp/jdk11.tar.gz \
      "https://api.adoptium.net/v3/binary/latest/11/ga/linux/${jarch}/jdk/hotspot/normal/eclipse?project=jdk" && \
    mkdir -p /opt/jdk-11 && \
    tar -xzf /tmp/jdk11.tar.gz -C /opt/jdk-11 --strip-components=1 && \
    rm /tmp/jdk11.tar.gz && \
    git clone --depth 1 --branch ${CAOM2_BRANCH} https://github.com/opencadc/caom2.git /tmp/caom2 && \
    cd /tmp/caom2/caom2-validator && \
    printf '\ndependencies {\n    implementation "org.opencadc:cadc-wcs:2.3.0"\n    implementation "org.opencadc:cadc-erfa:[1.0,2.0)"\n}\n' >> build.gradle && \
    JAVA_HOME=/opt/jdk-11 PATH=/opt/jdk-11/bin:$PATH ../gradlew --no-daemon installDist && \
    mkdir -p /opt/caom2-validator && \
    cp -a build/install/caom2-validator/. /opt/caom2-validator/ && \
    ln -s /opt/caom2-validator/bin/caom2-validator /usr/local/bin/caom2-validator && \
    cd / && \
    rm -rf /tmp/caom2 /root/.gradle

WORKDIR /usr/src/app
ADD https://rclone.org/install.sh /usr/src/app
RUN chmod 755 /usr/src/app/install.sh && /bin/bash -c "/usr/src/app/install.sh"

ARG OPENCADC_BRANCH=main
ARG OPENCADC_REPO=opencadc-metadata-curation

# --prefix /usr/local puts scripts in /usr/local/bin and config in /usr/local/.config,
# which is where docker-entrypoint.sh reads them.
RUN python3 -m pip install --prefix /usr/local --break-system-packages \
    matplotlib \
    git+https://github.com/${OPENCADC_REPO}/caom2pipe@${OPENCADC_BRANCH}#egg=caom2pipe

RUN python3 -m pip install --prefix /usr/local --break-system-packages \
    git+https://github.com/${OPENCADC_REPO}/possum2caom2@${OPENCADC_BRANCH}#egg=possum2caom2

RUN python3 - <<'PY'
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
ENV PATH=/usr/local/bin:/opt/jdk-11/bin:${PATH}

RUN useradd --create-home --shell /bin/bash cadcops
USER cadcops

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
