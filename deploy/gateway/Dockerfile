# syntax=docker/dockerfile:1.7
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

FROM node:22-alpine AS ui-builder
WORKDIR /ui
COPY studio/package.json studio/package-lock.json* studio/tsconfig.json studio/vite.config.ts studio/index.html ./
COPY studio/src ./src
RUN npm install --no-audit --no-fund && npm run build

FROM golang:1.26-alpine AS builder
ENV GOTOOLCHAIN=auto
ARG DGEM_VERSION=dev
ARG DGEM_REVISION=unknown
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
COPY --from=ui-builder /ui/dist ./studio/dist
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w -X github.com/GoogleCloudPlatform/dgem/cmd.Version=${DGEM_VERSION} -X github.com/GoogleCloudPlatform/dgem/cmd.Commit=${DGEM_REVISION}" -o /out/dgem .

FROM alpine:3.20
ARG DGEM_VERSION=dev
ARG DGEM_REVISION=unknown
# Default keeps Cloud Run/Vertex IAM auth enabled; pass --build-arg DGEM_GCP_AUTH=0 --build-arg DGEM_AIRGAP=1
# (or override via container env vars in K8s) for zero-egress air-gapped Kubernetes / GDC clusters.
ARG DGEM_GCP_AUTH=1
ARG DGEM_AIRGAP=0
LABEL org.opencontainers.image.title="dgem-gateway" \
      org.opencontainers.image.description="dgem HTTP/MCP gateway and Decision Studio" \
      org.opencontainers.image.source="https://github.com/GoogleCloudPlatform/dgem" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${DGEM_VERSION}" \
      org.opencontainers.image.revision="${DGEM_REVISION}" \
      dev.dgem.airgap="${DGEM_AIRGAP}"
RUN apk add --no-cache ca-certificates && \
    addgroup -g 65532 -S dgem && \
    adduser -u 65532 -S -G dgem -H -D dgem
WORKDIR /app
COPY --from=builder --chown=65532:65532 /out/dgem /app/dgem
COPY --chown=65532:65532 templates /app/templates
ENV PORT=8080 \
    DGEM_GCP_AUTH=${DGEM_GCP_AUTH} \
    DGEM_AIRGAP=${DGEM_AIRGAP} \
    DGEM_IMAGE_URLS=deny
EXPOSE 8080
USER 65532:65532
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD wget -qO- "http://127.0.0.1:${PORT:-8080}/health" >/dev/null || exit 1
ENTRYPOINT ["/app/dgem", "serve", "--host", "0.0.0.0", "--templates-dir", "/app/templates"]
