# PocketCartridgeAI

Android-only prototype for on-device Gemma 4 E2B inference with LiteRT-LM,
combined with swappable knowledge "cartridges" (`.pcart`) for local RAG.

The goal is a fully offline local AI whose knowledge can be exchanged by
swapping cartridges, without sending user input to the cloud.

## Build

Open this repository in Android Studio and let Gradle download the project
dependencies.

The prototype stores model files outside the APK under app-private storage.
It does not bundle a multi-gigabyte model.

## Thinking mode

The chat screen provides three thinking modes:

- **Auto**: uses a request-length and keyword-based heuristic
- **ON**: always adds a careful reasoning instruction to the prompt
- **OFF**: asks for a concise answer

The selected mode is stored in app-private SharedPreferences. The current
LiteRT-LM integration controls thinking through prompts rather than a
dedicated model API setting.

## Documents

- [ARCHITECTURE.md](ARCHITECTURE.md) - system design and component overview
- [ROADMAP.md](ROADMAP.md) - implementation status and planned phases
