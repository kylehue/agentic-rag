# Builds the dashboard and serves it with Caddy, which also proxies /api to
# the backend, so the browser talks to one origin.
FROM node:24-slim AS build
WORKDIR /dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci
COPY dashboard/ ./
ENV VITE_RAG_BASE_URL=/api
RUN npm run build

FROM caddy:2
COPY Caddyfile /etc/caddy/Caddyfile
COPY --from=build /dashboard/dist /srv
