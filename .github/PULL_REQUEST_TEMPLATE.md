## Summary
<!-- Briefly explain what this PR fixes or improves and link any related issue(s), e.g. Fixes #123 -->

## Root Cause / Motivation
<!-- For bug fixes: what exact code path or driver behavior caused the bug? -->

## Shader / Pipeline Cache Impact
<!-- Check ONE — this is required for release cache labels -->
- [ ] **NONE** — does not modify `crates/larp-shader/`, `shaders/`, or blob keys
- [ ] **PARTIAL** — changes specific shaders or replacement shaders only
- [ ] **FULL** — changes shader translation or cache layout globally

## Target Track & Risk Scope
- [ ] Safe for **Windows NVIDIA [Stable]** (`main`)
- [ ] AMD-specific (vendor-gated or targets `amd-test`)
- [ ] Linux / Proton-specific (gated behind `on_wine()` or `linux/` scripts)

## Testing & Verification
<!-- Be honest about what hardware you actually ran this on! -->
- [ ] `cargo test --workspace` passes (`0` failed)
- [ ] `cargo check --workspace --features diagnostics` passes
- [ ] `cargo build --release -p larp` succeeds
- [ ] Tested in-game on hardware: *(list GPU, driver, OS, profile — or state "unit-tested only")*

## PR Hygiene Checklist
- [ ] Focused on **one** clear fix or feature (no unrelated refactors or mega-PR bundles)
- [ ] No binary files (`.exe`, `.dll`, `.pdb`), copyrighted game assets, dumps, or third-party repack links
- [ ] Any `linux/*.sh` / `linux/*.env` edits use pure **LF** line endings
- [ ] Preserves native Windows PSO blob scoping in `crates/larp-gpu/src/pipeline/blobs.rs` (PR #376)
