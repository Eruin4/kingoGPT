# Original-goal audit — 2026-10-28

The original objective remains incomplete. This audit preserves all its requirements;
it does not treat the working API subset as proof of complete equivalence.

| Requirement | Current evidence | Assessment |
| --- | --- | --- |
| Analyze and improve KingoGPT | Current 0.53 source and independent wheel passed 950 tests each. Native HTTP/SSE, separate instructions, authenticated media and API state are implemented and documented. | Improvements demonstrated. |
| Upgrade Hermes to a level comparable to the actual OpenAI API | Real SDK 3.31 Chat/Responses calls and original Hermes file/tool/session workflows pass in recorded live checks. The current default client regression suite passed 22,119 tests, with 87 skipped and 40 subtests passed. Sampling, reasoning effort, output-token controls and complete native accounting remain unsupported. | Broad equivalence remains unproven; core workflow evidence is narrower than full platform behavior. |
| KingoGPT exclusively serves as the API-compatible server | Its independently installed wheel runs without Hermes or the OpenAI SDK. Entry points are the API server, authentication and transport diagnostics. The packaged agent and timetable modules are absent. The only subprocess execution is fixed FFmpeg media conversion. | Verified architectural separation. |
| Enhance both components independently | KingoGPT API and transport changes are independently packaged. Hermes retains its own provider adapters, tool dispatcher and integrations. The latest LearningX fix passed 407 integration tests and downloaded the actual pending presentation through the original browser authentication. | Independent improvements demonstrated. |
| Keep Hermes fundamentally consistent with its original design | Its AIAgent loop still dispatches through model_tools and the native registry. No Python imports of KingoGPT occur in the 3,346 current client source files. Sessions, memory, skills, permissions, messaging and cron remain Hermes-owned. | Structural and live-workflow evidence supports the invariant; the current default regression gate also passes. |
| Analyze the actual website and improve the process | Fresh Oct28 HTTPS reads match the Oct26 app, build manifest and query-client hashes. The authenticated native Playground schema still matches the Oct23 capture. Direct HTTP/SSE and native instruction delivery replace rendered-chat scraping for ordinary inference. | Analysis and resulting improvements verified. |

## Outstanding evidence and limitations

- The Oct28 default Hermes regression run passed 22,119 tests with 87 skipped and 40 subtests passed. Its terminal report is `goal-audit-client-qa-v2-20261028.json`. The default wrapper excludes external integration/e2e tests; recorded isolated live workflows provide separate evidence.
- The initial copied-source run omitted Git metadata and stopped 34 updater tests at the repository check. Initializing an isolated Git repository resolved that setup issue: 58 updater tests and then the complete default regression run passed without a product-code change.
- The observed native request schema exposes no verified sampling, reasoning-effort or output-token parameter mapping. Acceptance of an unknown field would not prove enforcement.
- A previous ordinary text generation with tools disabled omitted a requested final newline. Raw/streamed/stored API output matched the model output. The selected-source codec helps when caller tools are active; it does not establish universal model compliance.
- Native token usage, billing, hidden reasoning state, attachment erasure and all OpenAI platform features are not established by protocol compatibility.
- The LearningX downloader now retrieves the pending file. Its next scheduled sync must still confirm the external upload; the existing upload state has been preserved.

## Evidence locations

All private research records remain under the local task directory. No credentials or account payloads are included here.

- `array-answer-reference-final-verification-20261027.json`: current server source, package and SDK evidence.
- `learningx-download-final-verification-20261028.json`: current client source, integration tests and real file download.
- `goal-audit-structure-20261028.json`: source verification and cross-package import audit.
- `site/goal-audit-20261028/report.json`: fresh public assets and authenticated native request-schema comparison.
- `goal-audit-client-qa-v2-20261028.json`: current-client default regression run, including source and user-data preservation checks.
