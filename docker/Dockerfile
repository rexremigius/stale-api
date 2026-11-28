# Sandbox image for one pinned library environment.
#
# Built by `stale-api build-envs` (stale_api/envs.py), never by hand. The
# base image is pinned by digest. The first build of an environment installs
# the item's exact pins and writes a full lock (every transitive package at
# an exact version) to envs/locks/<env_key>.txt. After that, builds install
# from the lock with --no-deps, so every machine gets the same packages.
# Wheels only (--only-binary), so nothing is compiled from source.

ARG BASE_IMAGE=python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
FROM ${BASE_IMAGE}

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=0 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp

ARG NO_DEPS=0
ARG ENV_KEY=unset
COPY requirements.txt /opt/stale_api_env/requirements.txt
RUN if [ "$NO_DEPS" = "1" ]; then \
        pip install --no-deps --only-binary=:all: -r /opt/stale_api_env/requirements.txt ; \
    else \
        pip install --only-binary=:all: -r /opt/stale_api_env/requirements.txt ; \
    fi \
    && pip check

LABEL org.stale-api.env-key="${ENV_KEY}"
WORKDIR /tmp
