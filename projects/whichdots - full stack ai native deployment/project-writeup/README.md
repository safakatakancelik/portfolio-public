# whichdots: a full-stack, AI-native deployment

## 

Whichdots is essentially a context management app to serve agents B2A.

community site: [whichdots.com](http://whichdots.com)\
app: [app.whichdots.com](http://app.whichdots.com) (App's current state is owner only. Therefore you might not be able to access it. This is a project write up focusing on deployment to demonstrate such skills.)

The goal was a **complete, repeatable, AI-built deployment.**

In this write up I explain the deployment from how I organized the code to how I worked and deployed in detail with screenshots.

## Architecture

In the image below you can inspect a solution design and a sequence diagram.\
Essentially this is a serverless web app with an API which the MCP server also uses. Cloudflare workers are hosting the marketing and app services, Google Cloud Run hosts API and MCP service which uses Postgres database on Supabase. Resend handles email service. WAF, rate limiter, Turnstile from Cloudflare; Secret Manager of GCP, and Supabase Auth.

\
The development is contract based. Before any backend or frontend code, a data contract must be established in OpenAPI format, and then backend and frontend can separetely developed based on the contracts.

![Architecture and the full flow](images/diagrams.png)A browser or an AI agent reaches one of two Cloudflare Workers. The app Worker serves the web page and forwards `/api/*` to the api, and `/mcp` to the MCP server, adding a secret header so only Cloudflare can reach them. Both run as separate Google Cloud Run services that scale to zero. The api checks the sign-in token (a JWT from Supabase Auth) or an agent token, then reads and writes Supabase Postgres under row-level security. Every action is logged to an append-only events table. The marketing site is a separate Worker that takes newsletter sign-ups through Resend.

## The stack and what was built

| Layer | Tool | What was built with it |
| --- | --- | --- |
| Web app | React, Vite, TypeScript | Welcome and sign-in page, api status, agent tokens (make, list, revoke) |
| API | Python, FastAPI, asyncpg, uv | Actions per area and file, one data module, per-user and per-token limits |
| Contract | OpenAPI 3.1 (hand-written) | Types and models generated from it; the api is tested against it |
| MCP server | Python, MCP SDK | One tool, `check_connection`; stateless HTTP; token forwarded to the api |
| Edge | Cloudflare Workers, WAF, rate limit | Static hosting, `/api` and `/mcp` routing, origin secret, per-IP limit |
| Compute | Google Cloud Run (2 services) | `whichdots-api`, `whichdots-mcp`; scale to zero; spend cap |
| Database | Supabase Postgres, Auth | Row-level security, least-privilege role, append-only events, audit logging |
| Email | Resend | Newsletter and Auth emails, bounce webhook |
| CI/CD | GitHub Actions | 11 checks per PR; one hand-started deploy with image scan and size guard |
| Secrets | Secret Manager, Workload Identity | No stored cloud keys; deploy only from `main` |
| Docs | ADRs, specs, runbooks | 22 decision records, a feature walkthrough, a teardown and redeploy runbook |

## How it was built

research intent &gt; plan &gt; design &gt; build &gt; test &gt; deploy &gt; maintain

- The work was one small, reviewable step at a time: **one branch, one pull request per step**, tests and docs in the same PR, and the owner approving every merge.
- The contract came first (a change to `openapi.yaml` before any code), so the api, the MCP server and the web app could not drift apart.
- Decisions were never made by the agent: it brought candidates with a recommendation, and the owner chose, and each rule change became a numbered decision record.
- CI did the repetitive checking (types, tests, a contract fuzz test, license and secret scans, image scans), and it caught real mistakes, such as an api that refused a value its own contract allowed.

## Security and cost

- **Owner-only.** Sign-ups are off, and this is a deployment only project write up
- **Only the edge can call the services.** Direct calls to Cloud Run answer 403; the Worker adds a secret header, and the secret lives in Secret Manager.
- **Least privilege everywhere.** Separate runtime service accounts for the api and the MCP server; the MCP one can read one secret. The deploy account has no stored key.
- **Agent tokens are hashed, scoped and revocable.** They are shown once, and a revoked or expired token is refused.
- **Cost is tracked, not hoped.** Every service has a free limit, a trigger, a price and a stop in the cost register; a Cloud Run spend cap and a budget alert are set.

#### <u>Google Cloud Services and Service Accounts</u>

![Cloud Run services](images/cloud-run.png)![Service accounts, one per service](images/gcp-service-accounts.png)#### <u>Agent Token Creation in the App</u>

![The deployed app: welcome page, api status and agent tokens](images/app.png)#### <u>Cloudflare Workers</u>

![Cloudflare Workers: the app and the marketing site](images/cloudflare.png)#### <u>GitHub Repository Structure</u>

![The repo folder structure on GitHub](images/github-repo.png)#### <u>GitHub Actions</u>

![A green production deploy from GitHub Actions](images/github-actions.png)#### <u>Claude Code using the MCP server of the app.</u>

![The agent's check_connection result](images/check-connection.png)