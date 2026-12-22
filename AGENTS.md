# onnxruntime-unity-examples

Unity examples for [onnxruntime-unity](https://github.com/asus4/onnxruntime-unity).
Unity 6.7 LTS project. Code must work on both CoreCLR and IL2CPP.

## Layout

- `Assets/Samples/<Name>/`: one sample and its scene. `Index` is the menu scene.
- `Assets/Samples/UnitTestAdd/`: runs a tiny model on each execution provider. Use it as the smoke test.
- `Assets/Samples/Common/`: shared prefabs, scripts and textures.
- `Assets/Microsoft.ML.OnnxRuntime.UnityEx/`: experimental pre- and post-processing.

## Packages

- `Packages/manifest.json` uses the onnxruntime packages from npm.
- `./switch-local-package.sh local` uses `../onnxruntime-unity` instead. `./switch-local-package.sh 1.2.3` switches back.
- Never commit the local `file:` paths. Commit `manifest.json` and `packages-lock.json` with npm versions.
- Restart the Editor when the native libraries change. It keeps the old ones loaded.

## Models

- Small models are in Git LFS.
- Large models download on first use and are cached on the device.

## Editor and builds

- Open the Editor from Unity Hub, or with
  `open -a "/Applications/Unity/Hub/Editor/<version>/Unity.app" --args -projectPath "$PWD"`.
  When `unity open` or another terminal command starts Unity, macOS blocks the camera and microphone.
- Domain reload is off in Play Mode. Reset static state with `[AutoStaticsCleanup]` or by hand.
- Build macOS players for ARM64 only. ONNX Runtime has no Intel macOS library.
- Builds go to `Build/`, which git ignores.
- Every player build rewrites `ProjectSettings/MultiplayerManager.asset`.
