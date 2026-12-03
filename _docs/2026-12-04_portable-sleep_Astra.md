# Portable episode consolidation

The local change builds on handoff commit 6b12b74. A portable sleep pass evaluates the existing retention function on current, accessible, active portable episodes. It rehearses important episodes and removes sufficiently decayed low-salience episodes from current recall. The pass runs in a single SQLite write transaction including its history events. It leaves persona, superseded and retracted entries outside maintenance.

The new scope-specific pass lives in the existing ebbinghaus/store.py. Experience event recording in ebbinghaus/experience.py supports inclusion in the caller transaction. The existing periodic sleep API retains its behavior. tests/test_portable_sleep.py adds a fixed-clock acquisition and retention scenario and an injected failure that verifies rollback of both the row and its event.

All 47 Hakua tests passed on the local Windows host. The final argument validation was also tested with the two portable sleep tests. In a separate CPU handoff trial the 2B process selected CEDAR; Mini returned LYRA/CEDAR!, LYRA/ORCHID! after a correction and LYRA/UNKNOWN! after retraction, each with normal termination. These observations use two particular base GGUFs and one synthetic identity. The reverse trial and the sleep evidence are under H:/Strata/evidence/memory45-addressed-1204.

To disable, omit the new sleep call. A previously latent row remains part of source history. Prior adapters and cached conversations are separate copies. Production idle scheduling, installed applications and GPU execution were not exercised.
