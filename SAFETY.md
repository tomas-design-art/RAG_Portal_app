# PROJECT SAFETY RULES

This project uses local vector databases and cache folders.

All agents MUST follow these rules.

## 1) Strict Deletion Safety
1. Never delete directories outside the project root.
2. Never delete parent directories.
3. Never run recursive deletion on drive-level paths.

## 2) Allowed deletion targets (ONLY)
Allowed deletion targets are limited to the following directories:

- ./data/vectorstore
- ./cache
- ./tmp

## 3) Dangerous commands are forbidden unless path is confirmed
Do NOT execute destructive commands unless the exact path is confirmed:

- rm -rf
- rmdir /s
- del /s

## 4) Database cleaning rules
When cleaning databases:
- Only remove files inside `./data/vectorstore`
- Never remove the directory itself unless explicitly instructed in the spec
- Do not touch any other folders

## 5) Source protection (NEVER delete)
Source code and configuration files must never be deleted, including but not limited to:
- *.py, *.md, *.toml, *.yaml, *.yml, *.json, *.env, *.ini

## 6) If unsure, ask
If there is any uncertainty about deletion, the agent MUST ask before deleting anything.
