# Model-independent continuity

The public baseline is 2908c6b973dcac1048c1973426dc17ffb7b25d45. This local change adds scoped continuity to CompositeMemory. Opening the same authorized identity UUID selects the same directory after switching provider, model or process. A snapshot includes current explicitly portable persona records and only the requested current episode beliefs. Corrections retain the belief ID. Retractions disappear from future snapshots. The SQLite query runs before the size limit and returns a truncation flag. Existing unscoped stores keep their original paths.

The normal API is documented in README.md. New coverage in tests/test_identity_continuity.py exercises two identities, reconnect, persona retention, opt-in episode selection, correction, deletion, unapproved records, truncation and invalid identifiers. All 44 repository tests passed on Windows with Python 3.11, UTF-8 output and a valid subprocess stdin. The test uses synthetic records only.

The host must authorize the UUID, manage credentials and discard prior generated context at a revision change. A snapshot previously copied elsewhere has its own lifetime. SQLite audit history remains subject to existing retention. The implementation represents persistent identity, preferences and confirmed experience. Subjective experience is outside this observable contract.

To roll back, switch to the baseline commit and discontinue the new API. Scoped data remains in its own directory. Nothing was published.
