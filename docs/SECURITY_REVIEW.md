# Security review

Reviewed on 2026-12-22 by reading the code, running Bandit and pip-audit, and testing the attacks
below. This was a review by the author of the code, not an independent audit.

## Problems found and fixed

| Problem | Fix | Test |
|---|---|---|
| An invalid `DATABASE_URL` was printed in the error, including its password | Rejected values are hidden in settings errors | `test_invalid_values_are_rejected` |
| Without a login, any website open in the browser could post forms to the local API | Writes with a foreign `Origin` are refused, and unknown `Host` names are rejected | `test_writes_from_other_websites_are_refused` |
| JSON endpoints would have accepted bodies as large as an upload, held in memory | JSON bodies are limited to 1 MiB; only uploads may be larger | `test_oversized_files_and_requests_are_refused` |

## Checks

| Risk | Status |
|---|---|
| SQL injection | Queries use SQLAlchemy parameters; search escapes wildcards. Tested. |
| Path traversal | Storage paths come only from hashes; manifest file names cannot contain separators. Tested. |
| Unsafe uploads | Size limits apply while reading. Files are validated in a private staging directory before they are stored read-only. Tested. |
| Untrusted parsing | Only UTF-8 CSV and TSV. No compressed files, so no decompression bombs. |
| Unsafe deserialisation | No pickle. skops with an allow-list; an unexpected type is refused. Tested. |
| Secrets | `.env` is ignored by Git. The public development password is refused when `APP_ENV=production`. Tested. |
| Error messages | Responses never contain stack traces, paths, SQL or the rejected input. Tested. |
| Content injection in reports | Text from datasets is escaped, and reports are served as attachments. Tested. |
| CORS | No origin is allowed by default, and `*` is refused. Tested. |
| Command execution | Only `git`, `nvidia-smi`, `makeblastdb`, `blastp` and `phmmer`, with constant arguments, no shell and a timeout. Reviewed below. |
| Data tampering | Checksums are verified before each use; database triggers protect versions and the audit log. Tested. |
| Dependencies | Locked in `uv.lock`. pip-audit found no known vulnerabilities on 2026-12-22; CI repeats it. |

## Review of the external search tools (2026-12-22)

BLAST+ and HMMER are the only programs run with data-dependent input, so they were reviewed
separately.

- **No shell.** `subprocess.run` is called with an argument list. `shell=True` appears nowhere.
- **No data on the command line.** Sequences, identifiers and descriptions are written to files that
  NEXUS creates in a temporary directory; the arguments name only those files and numeric limits from
  a validated configuration. `test_identifiers_never_reach_a_command_line` searches with a sequence
  named `; rm -rf /` and asserts it never appears in any argument.
- **Full paths.** Programs are resolved with `shutil.which` and run by absolute path, so a directory
  earlier on the PATH than expected is still the user's own PATH, not one NEXUS constructs.
- **A timeout.** 30 minutes, after which the program is killed and the run fails with a reason. A
  search that would exceed it is a configuration error, not a hang.
- **Output is parsed, not trusted.** Only the tabular output is read, field by field, and every
  identifier is looked up in the sequences NEXUS loaded itself. An unexpected name raises rather than
  entering a result.
- **Temporary files are removed** when the search finishes, including the BLAST database.

Not addressed: the tools themselves are C programs reading files NEXUS wrote from validated FASTA
input. A malformed sequence cannot reach them, but a vulnerability in the tools would be out of
NEXUS's control. Keep them patched.

## Needed before anyone else can reach the API

1. ~~Authentication, and authorisation per project.~~ Done, 2026-12-22; see the review below.
2. TLS, for example from a reverse proxy.
3. A database account without superuser rights. The Compose account is a superuser.
4. ~~Rate limits and a storage quota.~~ Done, 2026-12-22; see the review below.
5. ~~An audit record of reads.~~ Done, 2026-12-22, behind `AUDIT_READS`; see the review below.
6. An independent security review.

## Review of the compound engine (2026-12-22)

RDKit parses SMILES strings that come from an uploaded file, so the input is untrusted. What was
checked:

- Parsing happens in RDKit's C++ code. A malformed string returns null rather than raising, which
  the loader treats as an error naming the row; RDKit's own complaints are silenced during parsing so
  that a file cannot flood the log. No SMILES text is interpolated into a shell command, a query or a
  file path anywhere.
- Size limits are enforced before any analysis: at most 200,000 rows, 200 heavy atoms and 2000
  daltons per compound. The engine refuses a set whose pair count exceeds `max_pairs`, which is what
  bounds the similarity step, the only quadratic part.
- `FilterCatalog` is built once at import from RDKit's own bundled PAINS definitions. Nothing reads a
  catalogue from the dataset.
- No RDKit molecule is ever serialised into the run result or the object store. Results hold
  canonical SMILES text and numbers only, so nothing unpickles a molecule later.
- Identifiers and SMILES reach the Markdown report through the existing `escape` helper, and SMILES
  are fenced in backticks; a crafted identifier cannot inject table syntax or a link.
- RDKit is pinned in `uv.lock` like every other dependency, and pip-audit covers it.

Not addressed: RDKit is a large C++ library and a crafted molecule file could in principle crash it.
Runs execute in the worker process, so a crash would take that process down rather than the API. A
worker sandbox is still on the list below.

## Review of the imaging engine (2026-12-22)

Image files are decoded by third-party C libraries, which makes them the most exposed input NEXUS
accepts. What was checked:

- Decoding goes through imageio's default plugins (Pillow for PNG, tifffile for TIFF). A file that
  cannot be decoded is reported as an error naming the file, not raised as a traceback, and the
  bytes are read by NEXUS rather than by imageio, which can otherwise leave a file handle open when
  it cannot determine the format.
- Size limits are enforced before decoding where possible: 100 MiB per file from the file system,
  and a pixel count of 64 million after decoding, which bounds the decompression bomb that a small
  file can expand into. The upload path's own byte limit applies first.
- Only `.png`, `.tif` and `.tiff` are accepted, by extension. A file with another extension is
  refused before any decoder sees it.
- Nothing in an image's own metadata is read or trusted: no EXIF, no TIFF tags, no embedded text.
  Nothing from a file name or a metadata row is interpolated into a command, a query or a path, and
  both reach the Markdown report through the existing escape helper.
- No image is written into the run's result or the object store. The result holds numbers and file
  names only, so nothing decodes an image again when a report is rendered.
- scikit-image, imageio, tifffile and Pillow are pinned in `uv.lock` and covered by pip-audit.

Not addressed: a crafted image could still crash or exhaust memory inside a decoder, as it could in
any program that reads images. Runs execute in the worker process, so the blast radius is that
process. A worker sandbox and a memory limit per run are on the list below.

## Review of the PubMed connector (2026-12-22)

This is the first part of NEXUS that makes an outbound request, so it was reviewed as a client
rather than as a parser alone.

- The request carries a tool name and nothing else. No email address, no user name, no project
  name and no dataset identifier leave the machine; an API key is sent only when the caller
  supplies one, and the key lives in the query object rather than in the manifest, so it is never
  written to a dataset or a report. A refused request used to repeat the key in its error message,
  and the HTTP client logged it at INFO; both are closed and tested.
- Redirects are not followed, so the client cannot be sent to another host by a response.
- Requests have a 30-second timeout, are limited to a configurable number of records, and are
  spaced out between batches, so the connector cannot be turned into a flood against the service.
- XML is parsed with `defusedxml`, not the standard library's parser, which protects against entity
  expansion and external entity attacks in a response.
- A response that cannot be read, a refused request and an empty result all raise
  `tool_unavailable`. Nothing falls back to a partial or invented corpus.
- Record text reaches the Markdown report through the existing escape helper, and a URL is built
  from the identifier rather than taken from the response, so a crafted record cannot inject a link.
- The licence the connector writes into every manifest states that abstracts are the publishers'
  copyrighted text and the corpus must not be redistributed.

The connector was run against the real service on 2026-12-22. A refusal for sending too fast (HTTP
429) and a passing server error are now tried again three times, after 1, 3 and 9 seconds, so a
service that keeps refusing gets at most four requests per batch.

Not addressed: an NCBI API key has not been used against the real service.

## Review of API authentication and authorisation (2026-12-22)

Until now every endpoint was open to anyone who could reach the port, which was the first item on
the list below. It now works like this.

- A key is `nxs_` plus 32 random bytes from `secrets.token_urlsafe`. The token is returned once, by
  `nexus key create` or `POST /api/v1/api-keys`, and is never stored: the row holds a SHA-256 of
  it. A plain SHA-256 is the right choice here and a password hash is not, because the secret is
  256 bits of randomness rather than something a person chose, so there is no guessing to slow
  down. Keys are looked up by hash, so a wrong token tells the caller nothing but that it is wrong,
  and no token is ever written to a log, an error or a report.
- Three roles, in order: reader, writer, admin. Reads need a reader, anything that writes needs a
  writer, and managing keys needs an admin. The check is on the ordered list, so an admin passes a
  writer's check without a second grant.
- A key reaches only the projects granted to it. Creating a project grants it to the key that
  created it, so a writer is not locked out of its own work. An admin reaches every project; this
  is a deliberate shortcut and is written down as such, because the alternative is granting the
  administrator every project one at a time.
- Project scoping is enforced in the query, not only on the response: `list_projects` and
  `list_runs` filter by the granted project ids, so a key cannot learn that a project exists by
  counting pages. Fetching a project, a run, a result, a report or a model that belongs to another
  project answers 403 rather than 404; that leaks the existence of an id, which is the accepted
  trade for an error a caller can act on.
- A missing or malformed credential answers 401 with `WWW-Authenticate: Bearer`; a valid key with
  too little authority answers 403. Neither response repeats the token.
- Revoked and expired keys stop working at the next request, and a revoked key stays in the table
  so that the audit log still names it. Key creation, grants and revocations are audit events.
- `/health` and `/ready` stay open, because a load balancer and a container probe have no key to
  send. They report liveness and the schema revision and no project data.

Not addressed: there is no rate limit on authentication, so a key can still be guessed at the speed
of the network; with 256-bit tokens this is not a practical attack, but a limit belongs on the list
below. Keys are long-lived unless `--expires-in-days` is given. There is no per-key read audit yet.

### Dependency audit, 2026-12-22

`pip-audit` reports CVE-2026-137940 against pillow 13.0.0, which has no fixed release. Pillow is
pulled in by imageio and scikit-image rather than used directly, and NEXUS only ever hands it image
files that the person running the platform registered themselves, so the exposure is limited to
files they already have on disk. Recorded as a known issue and to be upgraded when a fix ships.

## Review of the rate limit and the storage quota (2026-12-22)

Two ways to exhaust the platform were open: a loop could send requests as fast as the network
allows, and an upload loop could fill the disk until PostgreSQL itself stopped working.

- `RateLimitMiddleware` runs before authentication, so a flood never reaches the database. A caller
  is identified by a SHA-256 of its bearer token, never by the token itself, so no credential is
  held in middleware memory; a request with no usable key counts against its client address.
- The bucket table is capped at 10,000 callers and evicts the least recently seen first. Evicting a
  bucket only ever grants a fresh allowance, so the cap cannot be used to deny someone else service;
  what it prevents is a stream of distinct callers growing the table without bound.
- `/health` and `/ready` are exempt, because a container that cannot answer its probe is taken out
  of service, which is a worse outcome than the flood.
- A refusal answers 429 with `Retry-After`, rounded up so that a client that waits exactly that long
  is let through. The response repeats no part of the request.
- The limit is per process. Two uvicorn workers allow twice the rate between them. This is written
  down in the module and in the README, because a limit that is quietly weaker than it looks is
  worse than none; a deployment that needs an exact global rate sets it at the proxy.
- The storage quota is checked after staging and before anything is promoted, so a dataset that
  would cross the ceiling leaves no files behind: the staging directory is removed with the rest of
  the failed job. Storage is addressed by checksum, so content that is already stored does not count
  again, and the check asks the database which checksums it already holds rather than trusting the
  uploader.
- A full store answers 507 with the bytes used and the ceiling, which tells an operator what to
  change and tells an attacker only what any upload attempt would have revealed.

Not addressed: the limit counts requests, not work, so a small number of very large analyses still
costs more than many cheap requests. The quota covers registered dataset files; run artefacts and
reports are stored through the same object store but are not counted yet.

## Review of the audit actor and read auditing (2026-12-22)

The audit log recorded what changed but not who changed it, which made it a history rather than an
account. Two changes fixed that.

- `audit_events` gained `actor_api_key_id`, a nullable foreign key to `api_keys`. Null means the
  command line or the worker, neither of which carries a key, and a revoked key stays in the table
  precisely so that an old event still names it.
- The acting key travels in a context variable set for the duration of a request, not through every
  service signature, because the same services run from the command line where there is no key. The
  dependency that sets it is an asynchronous generator, so the value is set in the request's own
  task and is visible to the endpoint; a synchronous dependency runs in a worker thread with a copy
  of the context and the value would be lost. It is cleared when the request ends, which a test
  checks, so no request can be attributed to the key of the one before it.
- Reads of research data — a dataset, a run's results, a run's report, a model card — are recorded
  when `AUDIT_READS` is on. It is off by default, because a single-researcher install gains nothing
  from a row for every report it opens and those rows would outnumber everything else; an install
  that several people share turns it on.
- A read record holds the action, the entity, the request id, the acting key and the slug or id
  asked for. It holds no result data, so the log cannot become a second copy of the research data.

Not addressed: the log is append-only in the database and is not shipped anywhere, so an
administrator with database access can still read it and nothing else. There is no retention policy;
with `AUDIT_READS` on, the table grows with traffic and will eventually need pruning, which the
immutability trigger deliberately makes awkward.

## Personal data in DICOM files (2026-12-23)

DICOM is the first format NEXUS reads that normally carries personal data. The reader refuses a
file that still holds any of twenty identifying elements, or whose BurnedInAnnotation says text is
drawn into the pixels, and the error names the elements so that whoever prepared the file can
remove them. The names of those elements appear in the error; their values never do, so an error
message cannot leak a patient's name into a log or an API response.

Not addressed: nothing reads the pixels themselves for burned-in text, so a file whose annotation
element is absent is read with a warning only. UIDs are not treated as identifiers, although a
study's own UIDs can be linked back to it by whoever holds the original archive. NEXUS does not
de-identify anything, and passing this check is not a statement that a file is safe to publish.
## Review of the dashboard (2026-12-23)

The dashboard adds the first interface a browser reaches, so it adds the first attack surface that
is not an API client. Everything below was checked against the code in `apps/dashboard/`.

- **Authentication.** The dashboard has no account system of its own. A viewer signs in with an
  ordinary API key, which is verified by the same `authenticate_api_key` the API uses and then
  stored in a cookie. There is no second credential, no session table and no way to reach a page
  without a key that the API would also accept.
- **The cookie.** `HttpOnly` (no script can read it), `SameSite=Strict` (no other site can cause a
  request that carries it), `Secure` outside development, `Path=/dashboard`, and a 12-hour lifetime
  after which the key must be entered again. Signing out clears it.
- **Authorisation.** Every page reads through `get_viewer`, which rebuilds the same `Principal` the
  API builds, so project grants and the reader/writer/admin order are enforced by the same code.
  Pages that list datasets, runs, models or projects filter on the granted project ids in SQL
  rather than after the fact. The keys page requires `admin`. A test signs in with a reader key
  granted one project and checks that the other project's name appears nowhere in any page.
- **Writes.** There are exactly two `POST` routes, sign-in and sign-out. The dashboard cannot
  create, change or delete research data, so a cross-site request that somehow arrived would have
  nothing to act on; the sign-in form carries the cookie's own `SameSite=Strict` protection and the
  existing `CrossSiteWriteMiddleware` still applies to the API.
- **Rendered content.** Everything a page shows comes from an uploaded dataset or a generated
  report, so none of it is trusted. Jinja2 autoescaping is on, the SVG builders escape every label
  with `html.escape`, and reports are rendered by our own Markdown subset (`apps/dashboard/
  markup.py`) which escapes first and then emits only headings, paragraphs, lists, quotes, tables,
  code spans, bold and `http(s)` links. Raw HTML in a report is text, not markup, and a `javascript:`
  URL is not a link.
- **Scripts.** The only script on any page is six lines that apply a stored theme choice. There is
  no bundler, no dependency fetched at runtime and no third-party asset; the one stylesheet is
  served from the application itself.
- **Rate limiting.** `/dashboard/static` is exempt, because a page load fetches the stylesheet with
  every other request and the limit is meant for the API. Every other dashboard path counts against
  the same per-caller bucket as the API.
- **Switching it off.** `DASHBOARD_ENABLED=0` removes the routes entirely, for an install that
  wants the API alone.

Not addressed: a key typed into the sign-in form is sent in a form body, so the dashboard must be
behind TLS in any install that is not on `localhost` — the same requirement the API already has.
There is no CSRF token, which is justified only as long as the dashboard stays read-only; a page
that writes research data would need one.
