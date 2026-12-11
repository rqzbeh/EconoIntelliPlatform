# Issue tracker: Local Markdown

- Specs: `.scratch/<feature>/spec.md`.
- Tickets: `.scratch/<feature>/issues/NN-<slug>.md`, one file per ticket.
- Record status near the top and append history under `## Comments`.

## Wayfinding operations

- Store the map at `.scratch/<effort>/map.md`.
- Give each child a title, parent link, `wayfinder:<type>` label, `Type:`, and `Status:`.
- Record dependencies as `Blocked by: NN, NN`. A child is unblocked when all listed tickets are resolved.
- Take the first open, unblocked, unclaimed child by number. Set `Status: claimed` before work.
- Resolve by appending `## Answer`, setting `Status: resolved`, and adding a linked gist to the map’s Decisions so far.
