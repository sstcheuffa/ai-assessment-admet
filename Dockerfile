# Reproducible environment for assessing ADMET-AI v2.
#
# Two stages, because PyTDC and chemprop cannot coexist: PyTDC 1.1.15 pins
# dependency versions that conflict with chemprop 2.2.2 (this is ADMET-AI's own
# situation too - its docs tell you to use a separate Python 3.10 environment
# just to download the data). Rather than paper over that, the data stage and
# the model stage are separate images built from the same Dockerfile. Both run
# Python 3.13: PyTDC's own pins are bypassed with --no-deps, which is what makes
# the newer interpreter possible, and the packages its ADMET loaders actually
# import are pinned explicitly instead.
#
#   docker build --target data  -t admet-assess:data  .
#   docker build --target model -t admet-assess:model .
#
# The base images are referenced by tag here. For a build that has to resolve
# to the same bytes years later, replace each `FROM python:3.x-slim` with the
# `python@sha256:...` digest that `docker buildx imagetools inspect` reports for
# it at the time you build, and record that digest in the run's manifest. Tags
# move; digests do not. No digest is written in here, because a digest that was
# not resolved by the person building the image is a guess, and a wrong one
# fails the build in a way that looks like a network fault.

# ---------------------------------------------------------------- data stage
FROM python:3.13-slim AS data
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/assess
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && rm -rf /var/lib/apt/lists/*
# Optional extra trust anchors, for networks that intercept TLS. See ca/README.md.
ARG EXTRA_CA_BUNDLE=""
COPY ca ca
RUN if [ -n "$EXTRA_CA_BUNDLE" ] && [ -f "ca/$EXTRA_CA_BUNDLE" ]; then \
      install -m 0644 "ca/$EXTRA_CA_BUNDLE" /usr/local/share/ca-certificates/extra-ca.crt \
      && update-ca-certificates; \
    fi
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
COPY requirements/data.txt requirements/data.txt
# PyTDC 1.1.15 pins cellxgene-census==1.15.0, which has no wheel for several
# Python versions and is irrelevant to the ADMET loaders. It is installed
# without dependency resolution and the dependencies the ADMET loaders actually
# use are pinned explicitly in requirements/data.txt.
RUN pip install --no-deps "PyTDC==1.1.15" \
 && pip install -r requirements/data.txt
COPY pipelines/01_prepare_data.py pipelines/01_prepare_data.py
CMD ["python", "pipelines/01_prepare_data.py"]
# Only the data download runs here. Every analysis that touches RDKit runs in
# the model stage, so that one RDKit version is responsible for every
# canonicalisation, fingerprint and descriptor in the results.

# --------------------------------------------------------------- model stage
FROM python:3.13-slim AS model
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /opt/assess
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git libxrender1 libxext6 \
 && rm -rf /var/lib/apt/lists/*
# Optional extra trust anchors, for networks that intercept TLS. See ca/README.md.
ARG EXTRA_CA_BUNDLE=""
COPY ca ca
RUN if [ -n "$EXTRA_CA_BUNDLE" ] && [ -f "ca/$EXTRA_CA_BUNDLE" ]; then \
      install -m 0644 "ca/$EXTRA_CA_BUNDLE" /usr/local/share/ca-certificates/extra-ca.crt \
      && update-ca-certificates; \
    fi
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
COPY requirements/model.txt requirements/model.txt
# CPU wheels only. The GPU build pulls ~5 GB of CUDA libraries that this
# assessment never uses, and an image nobody can afford to rebuild is not a
# reproducible one.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
                --extra-index-url https://pypi.org/simple \
                -r requirements/model.txt
# ADMET-AI is installed from a pinned commit, not from PyPI's latest. The model
# checkpoints live inside the package, so the commit identifies the weights too.
ARG ADMET_AI_COMMIT=c65bf0418e19c65d7228f9e40da5d0152aade756
RUN pip install --no-deps "admet-ai @ git+https://github.com/swansonk14/admet_ai.git@${ADMET_AI_COMMIT}"
COPY src src
COPY pipelines pipelines
COPY tests tests
ENV PYTHONPATH=/opt/assess/src
# Recorded in every audit record by src/admet_assess/provenance.py. Supply the
# real values at build time: docker build --build-arg IMAGE_TAG=... .
ARG IMAGE_TAG=unset
ARG IMAGE_DIGEST=unset
ENV IMAGE_TAG=${IMAGE_TAG} IMAGE_DIGEST=${IMAGE_DIGEST} ADMET_AI_COMMIT=${ADMET_AI_COMMIT}
CMD ["python", "-m", "pytest", "-q", "tests"]
