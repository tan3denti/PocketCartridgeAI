# PocketCartridgeAI

Android-only prototype for on-device Gemma 4 E2B inference with LiteRT-LM.

## Build

Open this repository in Android Studio and let Gradle download the project dependencies.

The prototype stores model files outside the APK under app-private storage. It does not bundle a multi-gigabyte model.

## Thinking mode

The chat screen provides two thinking modes:

- **ON**: always adds a careful reasoning instruction to the prompt
- **OFF**: asks for a concise answer

The selected mode is stored in app-private SharedPreferences. The current LiteRT-LM integration controls thinking through prompts rather than a dedicated model API setting.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE) for details, including third-party components such as the
bundled Material Symbols icons. The bundled HTML & Web cartridge
(html-web-v1) is also Apache License 2.0; its entries are reorganized
from the legacy root cartridge into the current format at build time by
`tools/generate_sample_cartridge.py`, and a LICENSE.txt is included
inside the generated .pcart.
