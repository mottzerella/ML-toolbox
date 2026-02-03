#!/usr/bin/env node

import { MLAnalysisMCPServer } from './server.js';

function applyCliArgsToEnv(argv: string[]): void {
  // Keep parsing minimal and explicit (fail-fast).
  for (const arg of argv) {
    if (arg.startsWith('--transport=')) {
      process.env.MCP_TRANSPORT = arg.split('=', 2)[1];
      continue;
    }
    if (arg.startsWith('--port=')) {
      process.env.MCP_HTTP_PORT = arg.split('=', 2)[1];
      continue;
    }
  }
}

async function main(): Promise<void> {
  applyCliArgsToEnv(process.argv.slice(2));

  const server = new MLAnalysisMCPServer();

  process.on('SIGINT', () => {
    // fail-fast, no async teardown yet
    process.exit(0);
  });

  process.on('SIGTERM', () => {
    process.exit(0);
  });

  await server.start();
}

main().catch((err) => {
  // eslint-disable-next-line no-console
  console.error('Fatal error:', err);
  process.exit(1);
});

