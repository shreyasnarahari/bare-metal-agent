ARG KEYSTONE_PYTHON_BASE
FROM ${KEYSTONE_PYTHON_BASE}

COPY --chown=10001:10001 src /opt/keystone/src
COPY --chown=10001:10001 configs /opt/keystone/configs
COPY --chown=10001:10001 evaluation /opt/keystone/evaluation
WORKDIR /opt/keystone
ENV PYTHONPATH=/opt/keystone/src \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1
USER 10001:10001
