# What must an agent learn before a write?

Suppose two API versions use different default scopes. A request that
supplies an explicit record ID and scope can succeed under both versions.
A numeric input, in contrast, can mean dollars in one version and cents in
another. If a field locks after its first write, trying both values is
impossible.

ToolShift gives every policy the same finite set of possible versions.
Queries have a cost and return information about the hidden version.
The policy has to satisfy both required writes and preserve all protected
state. A write can leave the database intact for now and still prevent
completion under one of the remaining versions.

The first release covers three synthetic SQLite domains, two types of
write, an exact planner, static policies, linear policies and a small LoRA
pilot. A separate diagnostic changes how available queries partition the
versions. Discovering unknown API behavior is outside this setup.

See the [v0.1 archive](../PAPER.md) for experiment provenance and the
[planner definition](../../docs/oracle_semantics.md) for the completion test.
