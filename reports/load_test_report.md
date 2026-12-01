# Load Test Report

Generated: 2026-12-01 07:36

## Parameters
- **sessions**: 20
- **turns**: 5
- **reservations**: 20
- **mcp_calls**: 100
- **workers**: 8
- **llm_provider**: none
- **recorder**: McpRecorder

## Components

| Component | Ops | Errors | Throughput (ops/s) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
|---|---|---|---|---|---|---|---|
| chatbot dialogue (per message) | 100 | 0 | 32.3 | 224.63 | 235.83 | 340.25 | 357.73 |
| reservation dialogue + escalation (5 turns) | 20 | 0 | 7.1 | 1006.24 | 1066.19 | 1178.58 | 1193.41 |
| admin decision + resume + record | 20 | 0 | 27.37 | 267.48 | 212.69 | 482.4 | 485.2 |
| MCP record_reservation | 110 | 0 | 53.53 | 146.99 | 131.92 | 335.1 | 382.45 |

## Integrity checks

```json
{
  "admin_flow": {
    "approved": 15,
    "rejected": 5,
    "recorded_ok": 15,
    "users_notified": 20
  },
  "mcp": {
    "unique_entries": 100,
    "duplicate_submissions": 10,
    "recorded": 100,
    "detected_duplicates": 10
  }
}
```
