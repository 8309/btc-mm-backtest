# Bilingual README Design

## Goal

Replace the outdated README with a Chinese-English, section-by-section project guide that reflects both research rounds as of 2026-06-20. The document should help a future maintainer, research collaborator, or reviewer understand what was built, what the experiments showed, and how to reproduce the code without overstating strategy performance.

## Format

- Use Chinese first and English immediately afterward in every section.
- Keep tables bilingual where practical instead of duplicating them.
- Treat the README as a research overview; link to detailed experiment documents rather than reproducing every sweep.
- Keep commands, paths, strategy names, and metric values identical in both languages.

## Structure

1. Project overview and current status.
2. Research question, data scope, and simulation assumptions.
3. Current verdict with the strongest supporting results.
4. First-round and second-round research progress.
5. Backtesting engine and strategy capabilities.
6. Setup, tests, and representative experiment commands.
7. Data availability and repository exclusions.
8. Repository structure and detailed documentation links.
9. Limitations, production-readiness warning, and next research steps.

## Evidence Policy

- State clearly that the project has not found a production-ready profitable strategy.
- Distinguish early short-window wins from continuous and full-month evidence.
- Report the 14-day uncapped loss, full-month capped baseline loss, and daily-stop observations with their correct scope.
- Describe the second-round TrendTaker result as inventory-risk reduction on four selected trend-heavy windows, not as a profitability result.
- Do not claim validated LayeredQuote profitability because no formal result artifact is preserved in the repository.
- Explain that raw and large processed datasets are local and gitignored, not included in GitHub.

## Verification

- Check every numeric claim against the pause summary, experiment catalog, and committed result artifact.
- Verify referenced paths and runnable commands exist.
- Run the test suite after editing.
- Review the final diff to ensure unrelated untracked files are excluded.
