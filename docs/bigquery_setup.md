# BigQuery Setup

**Status:** Draft  
**Phase:** Phase 1

## 1. Purpose

Document the minimum environment required to query the public Google
Analytics sample dataset safely and reproducibly.

Do not commit credentials, service-account keys, or local authentication files.

## 2. Environment

| Item | Value |
|---|---|
| Google Cloud project ID | `[TODO]` |
| BigQuery location | `[TODO]` |
| Authentication method | `[TODO]` |
| Local operating system | macOS |
| Query interface | BigQuery Console / Python client |
| Setup date | `[TODO]` |

## 3. Authentication

Authentication method used:

[TODO]

Possible development option:

```text
Application Default Credentials
```

Credential files must not be committed to Git.

## 4. Public Dataset Access

Dataset:

```text
bigquery-public-data.google_analytics_sample
```

Access verification status:

```text
[TODO: Not tested / Successful / Failed]
```

## 5. Cost Controls

Document the controls used to prevent unexpected charges.

- [ ] Review estimated bytes before running queries
- [ ] Avoid `SELECT *` unless using a very small table
- [ ] Use date-suffixed tables or `_TABLE_SUFFIX`
- [ ] Set a maximum number of bytes billed when appropriate
- [ ] Record whether billing is enabled
- [ ] Confirm whether sandbox limitations apply

## 6. Access Test

Test query:

```text
sql/00_access_check.sql
```

Result:

- Date executed: `[TODO]`
- Query status: `[TODO]`
- Bytes processed: `[TODO]`
- Row count returned: `[TODO]`

## 7. Credential Safety

The repository must ignore:

```text
.env
*.json credentials
service-account files
local data exports
model artifacts
```

Exact ignore rules should be checked in `.gitignore`.

## 8. Reproduction Notes

Document the steps another developer would need to repeat the setup.

1. [TODO]
2. [TODO]
3. [TODO]

## 9. Completion Checklist

- [ ] Google Cloud project selected
- [ ] Public dataset accessible
- [ ] Small test query succeeds
- [ ] Estimated query cost reviewed
- [ ] No credentials committed
- [ ] Setup steps documented
