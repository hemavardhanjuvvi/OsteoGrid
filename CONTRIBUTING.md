# Contributing to OsteoGrid

Bug reports with a small reproducing script are the most useful contribution.

## Before you open a pull request

1. Run `pip install -e ".[test]"`, then `ruff check .` and `pytest`.
2. Add a test for every behaviour change. Prefer a check against an exact solution, a conservation law or a published value over a stored number.
3. Say where every physical constant comes from.

## Licence for contributions

OsteoGrid is offered under the PolyForm Noncommercial License 1.0.0, and its author also offers commercial licences. To keep both possible, every contribution needs the following grant.

By submitting a contribution (code, documentation, data or tests) you confirm that you wrote it or otherwise have the right to submit it. You license it to Hemavardhan Juvvi (hemavardhanjuvvi) under the PolyForm Noncommercial License 1.0.0. You also grant him a perpetual, worldwide, non-exclusive, royalty-free, irrevocable licence to use, copy, modify, distribute, sublicense and relicense the contribution under any terms, including commercial licences. You keep the copyright in your contribution.

Sign off each commit (`git commit -s`) to certify the [Developer Certificate of Origin 1.1](https://developercertificate.org/) and to accept the grant above. Pull requests with unsigned commits are not merged.

If your employer has rights in your work, get its permission before contributing.
