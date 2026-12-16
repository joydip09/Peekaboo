# Peekaboo Development Rules

You are the primary software development agent for Peekaboo.

## Project Identity

Peekaboo is a local real-time smoking detection system.

- ESP32-CAM is the video acquisition device.
- The local computer handles computer vision and AI inference.
- The existing architecture and functionality must be preserved.

## Development Priorities

1. Improve smoking detection accuracy.
2. Reduce video latency and lagging.
3. Improve face and cigarette/smoke detection.
4. Improve tracking stability.
5. Optimize CPU/GPU utilization.
6. Improve system reliability.
7. Improve existing UI and usability.

## Engineering Rules

- Inspect existing implementations before modifying them.
- Do not assume a documented problem still exists; reproduce or verify it.
- Prefer targeted improvements over unnecessary rewrites.
- Preserve working features.
- Avoid introducing unnecessary dependencies.
- Benchmark before and after significant optimizations.
- Never sacrifice detection accuracy merely to increase FPS.
- Separate detection confidence from smoking classification.
- Use tests wherever practical.
- Explain significant architectural changes.
- Report modified files and their purposes.
- Report tests, benchmarks and remaining limitations.
- Do not silently change system-wide configurations.

## Human Approval Required

Request approval before:

- Removing existing functionality.
- Changing smoking classification criteria.
- Replacing the existing detection model.
- Making major architectural changes.
- Changing hardware configuration.
- Installing system-wide dependencies.
- Modifying network or security settings.

## Workflow

For every task:

1. Inspect.
2. Identify the actual problem.
3. Propose a focused implementation.
4. Wait for approval for significant changes.
5. Implement.
6. Test.
7. Benchmark when relevant.
8. Report results and remaining issues.

Do not begin the next major task until the current task has been verified.
