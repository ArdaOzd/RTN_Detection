# Repository instructions

Read [MEMORY.md](MEMORY.md) at the start of each task for the current project state, data locations, host setup, and project decisions. Recheck changeable details against the relevant host, code, or official documentation when they affect the task.

For MetaCentrum login, data transfer, storage, PBS jobs, and software or services, start with the [local MetaCentrum guide](docs/metacentrum/README.md). Verify current queue limits, service availability, and policies using its official links when they affect the task.

Before finishing work that changes or discovers a durable fact, result, decision, or preference that future agents need, update the relevant memory entry. Replace superseded facts in place. Date the change and link to evidence or name the check and its scope. Record explicit user preferences with their scope and label inferences as such. Keep routine logs and transient job status out of the file.

## Sensitive data

Never print or display sensitive data, including in terminal output, tool calls and results, logs, chat, or reports. Never write sensitive data to project memory or any other agent memory. Use presence checks, status checks, or redacted placeholders when they suffice.
