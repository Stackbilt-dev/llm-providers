#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Mirror the CI test job on the active Node version.
npm ci --ignore-scripts
npm run typecheck
npm test
npm run test:package
npm run test:worker-import
npm run test:worker-cache --if-present
npm run test:worker-gateway --if-present
npm run test:worker-concurrency --if-present
npm audit --omit=dev
