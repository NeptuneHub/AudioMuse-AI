# Contributing to AudioMuse-AI

Thank you for considering a contribution to AudioMuse-AI. Open-source projects thrive on the collective effort and expertise of their communities, and every contribution, regardless of size, is highly valued.

The vision of AudioMuse-AI is to bring Sonic Analysis open and free to the higher number of user possible. So each change should aim to bring it more usebul from more and more users.

Remember that contributing not only means develop code, also suggest new feature, highlight a bug or just share your feedback (good or bad is always important) by an [issue](https://github.com/NeptuneHub/AudioMuse-AI/issues) is also contributing.

Multiple information can be found in the [docs](docs/) folder.

> Issues, discussions, PRs, comments in code, and any other interaction MUST be written in English. We reserve the right not to reply to and to close them if they are not.

> The maintainer reserves the right to close any contribution that does not follow these rules.

## High-Level Architecture
To contribute effectively, it is crucial to understand that AudioMuse-AI is not a monolithic program. It is a multi-service, containerized application designed for robustness, scalability, and a clear separation of concerns. This architecture is composed of several core components that work in concert.
* **Flask Web Application (audiomuse-ai-flask):** Here is the front-end of the application, intended as both an HTML page and an API. Here also lives the logic of the services that are synchronous, such as getting similar songs.
* **Queue Workers (audiomuse-ai-worker):** This is for tasks that need to be executed asynchronously, such as analyzing songs, performing clustering, or reconstructing the index for similar song searches. With a PostgreSQL-backed queue and a Kubernetes architecture, it is possible to spawn more workers to increase scalability and availability.
* **PostgreSQL Database (postgres-deployment):** The database. Not only the analysis live here but also the log status and the async task queue.

## Supported Architecture and Mediaserver
AudioMuse-AI support both Intel and Arm architecture. Avoid code that will not work on both except for very specific case. If you're not able to test on both architecture, add this in the PR description.

AudioMuse-AI is also shipped as native app for MacOS, Linux and Windows and your change must avoid to brake them-

Multiple mediaserver are supported. Try to don't introduce change that can distrupt one or the other mediaserver. If you're not able to test on all mediaserver, add this in the PR description.


## **The Codebase Map**

The following table details the most important paths in the repository, their purpose, and the key technologies associated with them.

| Path | Purpose |
| :---- | :---- |
| app.py, app_*.py | The main entry point for the Flask web application. It handles the initialization of the Flask app, database connections, and the registration of API routes and blueprints. |
| tasks/ | **The Core Logic Hub.** This is where the most intensive computations occur. Each API or async task then point to an specific implementation in this directory|
| tasks/mediaserver/ | In this package the generic methods to interact with the mediaservers (`__init__.py`) dispatch to the specific backend (`navidrome.py`, `jellyfin.py`, `emby.py`, `lyrion.py`) |
| tasks/ai/ | All AI code. The Instant Playlist asks the AI once, to fill in a form about the request: the form and its checks are in `tasks/ai/request_form.py`, the prompts in `tasks/ai/prompts.py`. `tasks/ai/planner.py` turns the form into searches and runs them. The searches are listed in `tasks/ai/tools.py` and written in `tasks/ai/tool_impl.py`. `tasks/ai/api.py` is the provider dispatcher (`fill_form()`), with backends in `tasks/ai/providers/{openai,gemini,mistral}.py` (openai.py also drives Ollama). Vocabulary normalization helpers in `tasks/ai/vocab.py`. |
| config.py | Contains the application's default, non-sensitive configuration parameters. These values serve as fallbacks and can be easily overridden by environment variables, providing a flexible and secure configuration system. |
| Authentication | Configured in `config.py` by `AUTH_ENABLED`, `AUDIOMUSE_USER`, `AUDIOMUSE_PASSWORD`, `API_TOKEN`, and `JWT_SECRET`. Enforcement happens in `app.py` and `app_helepr.py` functionality |
| static/ & templates/ | These directories contain all frontend assets. |
| deployment/ | This contains deployment example but also the supervisord configuration |
| Dockerfile| These files contain the instructions for building the OCI-compatible container images for the application. |
| .github/ | This directory holds GitHub-specific configuration files, such as issue templates, pull request templates, and potentially continuous integration/continuous deployment (CI/CD) workflows.1 |
| test/ | This directory holds unit and integration test. A sentence that the Instant Playlist understands wrong becomes a new line in `test/live/chat_requests.json`, not a new rule; how to run it is written in `test/live/test_chat_understanding.py` |
| native-build/ | This directory holds all the scripts and file needed for the macOS, Windows and Linux native build|

## **Prerequisites**

The development environment for AudioMuse-AI is fully containerized to ensure consistency and simplify setup. The only required tools are:

* **Git:** For version control and interacting with the GitHub repository.  
* **Docker and Docker Compose:** For building and running the containerized application stack.
* **Python dependencies:** Need to run unit and integration test locally before push the code.

## **How to compile**

If you have a k3s (kubernetes) cluster at home, I highly recommend to deploy a local registry and then directly deploy the image against it. To do that I suggest to follow my [private-registry how-to](https://github.com/NeptuneHub/k3s-supreme-waffle/tree/main/private-registry)

If you don't have K3s (kubernetes) at home, you can just use docker-compose to compile the `docker-compose.yaml` file on the flight. Remember to point it to your local image by changing this:

```
audiomuse-ai-flask:
    image: ghcr.io/neptunehub/audiomuse-ai:0.6.5-beta
    # ... rest of the service definition
```

to something like this:
```
audiomuse-ai-flask:
    build:
      context: .  # <-- ADD THIS: Tells Docker to look for the Dockerfile in the current directory
      dockerfile: Dockerfile # <-- ADD THIS: Specifies the name of the Dockerfile
    image: audiomuse-ai:dev # <-- CHANGE THIS: Give your local build a new, clear name
    # ... rest of the service definition
```

for both `flask` and `worker` container. Then you can just run&build with this command:

```
docker-compose up --build -d
```
## Use of AI
AudioMuse-AI is developed with the help of AI, so its use is accepted, but it must be done responsibly.

- Issue and PR descriptions MUST be written by a human who understands and can explain the problem, proposal, and changes being submitted. At least 2/3 of the issue and PR description MUST be written by the human. AVOID wall of text full written by AI.
- AI can be used to develop bug fixes and new functionality, provided that the contributor understands, reviews, and takes responsibility for 100% of the submitted code.
- All changes MUST include appropriate unit, integration, and end-to-end tests. Contributors MUST also manually test the running software under different scenarios before submitting a PR.
- PRs submitted autonomously by AI agents or bots without meaningful human supervision will be **CLOSED AUTOMATICALLY, WITHOUT REVIEW**.

## **PR**
### Before You Start
0. Remember that **AudioMuse-AI is under AGPLv3 license**, your own code, plus any third-party libraries, frameworks, or models you introduce MUST align with AGPLv3
1. **Check existing PRs and issues** to avoid duplicate work
2. **Discuss WHAT you want to implement and HOW first** or in an existing issue (if you want to solve it) or creating a new one if the topic is not already covered (use feature label for feature, bug for bugfix)

### PR Requirements
When submitting a pull request, ensure:

* **Clear description:** Explain what the PR achieves and why the change is needed with **HUMAN generated** text. Also clearly explain how you tested it and how to replicate those tests
* **Link the PR to an existing issue:** in this way you work on something already agreed on and you avoid many rework.
* **Testing:** Verify core features work on at least one architecture (Intel/ARM) and one media server:
  * Analysis and Clustering
  * Instant Playlist
  * Playlist from Similar Song
  * Song Path
  * Sonic Fingerprint
  * *(Basically, test each function in the integrated front-end menu at least once)*
* **Automated tests:** Any PR that adds or changes major functionality MUST include automated tests (unit, integration and/or end-to-end, under `test/`) that cover that functionality. Run `pytest test/unit/`, `pytest test/integration/` and `bash test/e2e/run_local.sh` locally before pushing, and make sure the CI Unit Tests, Integration Tests and End-to-End Tests workflows pass. A change to a user-facing feature should keep (or extend) its module under `test/e2e/`, which drives the real stack (see `test/e2e/README.md`).
* **AGPLv3 License compliance:** Your code must align with AudioMuse-AI's license
* **CPU Compatibility:** AudioMuse-AI supports both Intel and ARM CPUs, including older Intel processors. PRs that introduce dependencies breaking compatibility with older CPUs will not be merged
* **Documentation:** If needed, update the documentation

> Important: Prefear opening small PR, focused on specific functionality that directly add value. Avoid to change multiple unrelated functionality to facilitate test.

> Missing requirements may lead to requests for additional information and, if not provided, the PR may be closed. Regardless of the above, the final decision to merge a pull request is at the maintainer’s discretion.

### Linting, Code Style and test
All of this is enforced by CI (`.github/workflows/lint-*.yml`), so run it locally before pushing:

* **Naming:** snake_case for functions/variables (`song_count`, `get_albums()`), no trailing whitespace, and end every file with a single newline.
* **Imports at the top:** keep imports at the top of the file; only move one inside a function when it's truly necessary.
* **One config default:** define each tunable once in `config.py` and import `config.NAME`.
* **Plain ASCII, no emoji:** `.py` files stay plain ASCII. Emoji are still fine if used in a moderate way in HTML/templates and frontend JS.
* **flake8 + ruff:** `flake8 --select=E9,F,W605,E711,E712,E713,E714,E722,E401` catches syntax errors and pyflakes issues. Test it before raising a PR.
* **codespell:** must pass repo-wide; fix real typos, and add genuine false positives (with a short reason) to `.codespellrc`.
* **LF line endings & mypy:** every file must use LF line endings (no CRLF).
* **Backslashes in SQL:** a pattern passed as a `%s` parameter needs nothing, psycopg2 quotes it for the server. A backslash written inside the SQL text itself (an `ESCAPE` clause or an inline `LIKE` pattern) must be an E-prefixed literal, so `ESCAPE E'\\'` reaches the server and reads the same with `standard_conforming_strings` on or off (#901). Enforced by `test/unit/test_no_backslash_escape_clause_in_source.py`.
* **Repo-wide unit, integration and end-to-end tests:** beyond the lint tools above, `pytest test/unit/` and `pytest test/integration/` run the unit and integration suites, and `bash test/e2e/run_local.sh` boots the real stack (Postgres, Navidrome, gunicorn, workers) for the end-to-end functional suite.
* **Exeternal tools:** Sonarcloud and eventually AI review will run on PR.

### How to Open a Draft PR
1. Push your branch to your fork
2. Go to the main repository and click **"New Pull Request"**
3. Select your fork and branch
4. Click the dropdown arrow next to **"Create Pull Request"**
5. Select **"Create Draft Pull Request"**
6. Once ready for review, click **"Ready for review"** in the PR

This workflow helps avoid spending time on PRs that may not align with project goals.


##  **Related Repositories** 
Below the full list of related repository. When you submit a PR avoid to introduce change that could brake one or more of this repository:
  > * [AudioMuse-AI](https://github.com/NeptuneHub/AudioMuse-AI): the core application, it run Flask and Worker containers to actually run all the feature;
  > * [AudioMuse-AI Helm Chart](https://github.com/NeptuneHub/AudioMuse-AI-helm): helm chart for easy installation on Kubernetes;
  > * [AudioMuse-AI Plugin for Navidrome](https://github.com/NeptuneHub/AudioMuse-AI-NV-plugin): Navidrome Plugin;
  > * [AudioMuse-AI Plugin for Jellyfin](https://github.com/NeptuneHub/audiomuse-ai-plugin): Jellyfin Plugin;
  > * [AudioMuse-AI MusicServer](https://github.com/NeptuneHub/AudioMuse-AI-MusicServer): Open Subosnic like Music Sever with integrated sonic functionality.


## **Security**

To report a security vulnerability, please do **not** open a public issue or PR. Follow the private process documented in [SECURITY.md](SECURITY.md).

## **Questions**

For any question you can [raise an issue](https://github.com/NeptuneHub/AudioMuse-AI/issues)

