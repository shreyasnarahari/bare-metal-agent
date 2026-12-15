ARG KEYSTONE_EDGE_BASE
FROM ${KEYSTONE_EDGE_BASE}

COPY --chown=10001:10001 deployment/images/nginx.conf /etc/nginx/nginx.conf
ENV DO_NOT_TRACK=1
USER 10001:10001
