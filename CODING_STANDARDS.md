# Coding standards

## Refactors

Keep a refactor only when a named input causes a wrong result today. Drop speculative drift cleanup.

## Upstream 400 errors

When a diff changes a thinking map to fix an upstream 400, require the captured outgoing body in the review. A map edit alone is not evidence.

Capture the body at the `fetch` boundary or with a mock at that boundary. Report a missing body as a finding.
