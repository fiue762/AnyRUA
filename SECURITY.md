# Security

## AnyRUA simulator cockpit

- Keep the cockpit, MCP HTTP service and simulator worker on loopback. They have no per-user authentication. Anyone with access can control the session. Use a [private tunnel](docs/NATIVE_SETUP.md) for a remote host.
- Manual gestures work without a provider. SkyDive sends camera images, the task, control positions, robot readings and selected motion feedback to the configured model. Keep simulator object poses, segmentation, rewards and task verdicts out of model decisions. For external clients use the [filtered observation routes](docs/NATIVE_SETUP.md#feedback-for-decisions). The same server exposes operator diagnostics, so give an untrusted agent only an allowlisted set of tools.
- **Test Connection** sends a short text request. Check the endpoint before sending credentials or frames. The `ollama`, `vllm` and `lmstudio` presets each use their own optional key. They do not inherit `OPENAI_COMPATIBLE_API_KEY`. Credentials follow the selected provider across URL changes. Before changing a provider's URL, clear any previous credentials for that provider, including its environment variables.
- Keys entered in the API dialog are held by the cockpit process. On macOS and Linux, selecting **Remember key locally** writes that provider's supplied key and URL in plaintext to `~/.config/freefall/anyrua_keys.json` with mode `0600` on the machine running the cockpit. Windows supports session-only credentials. To remove a saved entry, select the provider, check **Remember key locally** and use **Clear Key**. Environment variables are managed separately.
- Inspect recordings and reports in `runs/` before sharing them. They can include images, instructions, model output and file paths.
- The simulator uses its own controls. Press Esc to hold motion and press it again within 0.8 seconds to stop the agent.

## Reporting a vulnerability

Use **Security → Report a vulnerability** on the GitHub repository for private reports. Include the affected version, component, impact and minimal reproduction. Remove credentials, recorded screens and personal paths. Keep vulnerability details out of public issues and pull requests.
