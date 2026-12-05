# Security Policy

## Supported versions

Security fixes go into the latest release and the `main` branch. Older
releases are not patched; please upgrade.

| Version | Supported |
| --- | --- |
| latest release (0.x) | yes |
| `main` | yes |
| anything older | no |

## Reporting a vulnerability

Please do **not** open a public issue for a security problem.

Report it privately with GitHub's private vulnerability reporting:

1. Go to the repository's **Security** tab.
2. Choose **Report a vulnerability**
   ([direct link](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/security/advisories/new)).
3. Describe the problem, the affected version or commit, and steps to
   reproduce it.

Only the maintainers can see the report. Include no secrets or real
credentials in it.

<!-- MAINTAINER: private vulnerability reporting must be enabled under
Settings > Code security. Until then the link above does not work; add a
contact address here if you want one. -->

We aim to acknowledge a report within a few days and to tell you what we plan
to do; this is a volunteer-run project, so there is no guaranteed response
time. Please give us a reasonable chance to fix the problem before you disclose
it publicly.

## Scope

The project is a simulation environment with an HTTP/WebSocket server and a
Gradio dashboard. Relevant reports include problems in the server (`apm_env/server/`),
the Docker image, the build and release workflows, and dependencies we pin.
Scoring exploits (a policy that earns a high score by degenerate behaviour) are
not security issues; report them as normal issues using the bug template.
