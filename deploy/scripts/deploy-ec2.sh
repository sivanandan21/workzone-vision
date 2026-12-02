#!/usr/bin/env bash
set -euo pipefail

ENV_FILE="${WORKZONE_ENV_FILE:-/opt/workzone-vision/.env}"
COMPOSE_FILE="${WORKZONE_COMPOSE_FILE:-deploy/docker-compose.prod.yml}"
NGROK_CFG="${WORKZONE_NGROK_CONFIG:-/opt/workzone-vision/ngrok.yml}"

if [ ! -f "$ENV_FILE" ]; then
    echo "ERROR: Missing $ENV_FILE. Run deploy/scripts/ec2-bootstrap.sh first."
    exit 1
fi

WORKZONE_DOMAIN_VAL=$(grep -E '^WORKZONE_DOMAIN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d '\r' || true)
if [ -z "$WORKZONE_DOMAIN_VAL" ]; then
    PUBLIC_IP=$(curl -fsS --max-time 3 http://checkip.amazonaws.com 2>/dev/null || echo "43.204.146.167")
    WORKZONE_DOMAIN_VAL="$(printf '%s' "$PUBLIC_IP" | tr '.' '-').sslip.io"
    if [ -w "$ENV_FILE" ]; then
        printf '\nWORKZONE_DOMAIN=%s\n' "$WORKZONE_DOMAIN_VAL" >> "$ENV_FILE"
    fi
fi
export WORKZONE_DOMAIN="$WORKZONE_DOMAIN_VAL"

NGROK_TOKEN=$(grep -E '^NGROK_AUTHTOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d '\r' || true)
NGROK_DOMAIN_VAL=$(grep -E '^NGROK_DOMAIN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d '\r' | sed -E 's|^https?://||; s|/.*$||; s/[[:space:]]//g' || true)

COMPOSE_PROFILES=()
EXTRA_COMPOSE_ARGS=()
ENABLE_CLOUD_EDGE_VAL=$(grep -E '^ENABLE_CLOUD_EDGE=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d '\r' | tr '[:upper:]' '[:lower:]' || true)
if [ "$ENABLE_CLOUD_EDGE_VAL" = "true" ] || [ "$ENABLE_CLOUD_EDGE_VAL" = "1" ]; then
    COMPOSE_PROFILES+=(--profile live-cameras)
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        EXTRA_COMPOSE_ARGS+=(-f deploy/docker-compose.gpu.yml)
        echo "NVIDIA GPU detected on EC2: enabling CUDA workzone-edge container."
    else
        echo "Cloud edge enabled on CPU (for real-time dual-camera RFDETRLarge, use GPU EC2 such as g4dn.xlarge)."
    fi
fi
if [ -n "$NGROK_TOKEN" ]; then
    if [ -n "$NGROK_DOMAIN_VAL" ]; then
        cat <<EOF > "$NGROK_CFG"
version: "2"
tunnels:
  workzone:
    proto: http
    addr: frontend:80
    domain: ${NGROK_DOMAIN_VAL}
EOF
    else
        cat <<EOF > "$NGROK_CFG"
version: "2"
tunnels:
  workzone:
    proto: http
    addr: frontend:80
EOF
    fi
    COMPOSE_PROFILES+=(--profile ngrok)
    echo "ngrok HTTPS tunnel enabled in deploy."
fi

echo "=== Deploying WorkZone Vision (PostgreSQL + Backend + Dashboard) ==="
docker compose -p workzone-vision --env-file "$ENV_FILE" -f "$COMPOSE_FILE" "${EXTRA_COMPOSE_ARGS[@]}" "${COMPOSE_PROFILES[@]}" up -d --build --remove-orphans

echo "Waiting for health check at http://127.0.0.1/api/health ..."
for i in $(seq 1 30); do
    if curl -fsS http://127.0.0.1/api/health >/dev/null 2>&1; then
        echo "Health check PASSED:"
        curl -fsS http://127.0.0.1/api/health
        echo ""
        echo "Dashboard HTTPS URL  : https://${WORKZONE_DOMAIN}/"
        if [ -n "$NGROK_TOKEN" ]; then
            NGROK_URL=$(curl -fsS http://127.0.0.1:4040/api/tunnels 2>/dev/null | grep -oE '"public_url":"https://[^"]+"' | head -n 1 | cut -d'"' -f4 || true)
            if [ -n "$NGROK_URL" ]; then
                echo "ngrok Public HTTPS URL: ${NGROK_URL}"
            fi
        fi
        docker image prune -f >/dev/null 2>&1 || true
        exit 0
    fi
    sleep 2
done

echo "ERROR: Backend health check failed after 60s."
docker compose -p workzone-vision --env-file "$ENV_FILE" -f "$COMPOSE_FILE" logs --tail=80 backend frontend postgres
exit 1
