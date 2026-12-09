# Explicit final text and blank results

Responses messages produced by a validated literal answer-reference decision
carry `phase: "final_answer"`. This labels the gateway's observed finish decision;
it does not attest the native model's identity or hidden reasoning. The public
content is the selected actual supplied string, including an empty string or
whitespace-only value. The phase survives streaming, retrieval and replay.

Original Hermes distinguishes a completed Responses final message with actual
typed text from missing output. It retains the final message and exact blank
text, completes once, and persists the same value. Earlier commentary remains
separate protocol history and cannot substitute for an explicitly blank final.
Missing, unphased and incomplete output retain the existing recovery behavior.

The server's Chat Completions representation returns exact empty text with its
existing terminal shape. Hermes keeps its usual empty-output recovery by default;
an application can opt in to accepting an explicitly stopped empty or
whitespace-only Chat answer with `agent.accept_explicit_empty_text`. A provider
failure with that same shape is indistinguishable and is accepted too. No
proprietary Chat phase field is added to imply a standard contract.

Summarization, refusal, caller tool execution and the original agent loop retain
their existing mechanisms. This repair does not
establish universal native fidelity or fix earlier stale-reference choices.

The [official Responses phase guidance](https://developers.openai.com/api/docs/guides/reasoning#phase-parameter)
distinguishes intermediate commentary from the completed answer and recommends
preserving original assistant phase values during manual replay.
