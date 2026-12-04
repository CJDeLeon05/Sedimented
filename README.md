# The Sedimented (R.E.P.O. mod)

<p align="center"><img src="images/glory_to_limbus_company.png" width="420" alt="Glory to Limbus Company!"></p>

The Sedimented from Limbus Company's Canto X as a R.E.P.O. enemy: red light, green light.

She roams the level and hunts anyone close enough to hear her theme. Every few seconds she stops, a "shh" plays, the lights
in the rooms around her flicker and go out, and she freezes. Anyone who was in range when the shh played is in the round:
move while it's dark and you die. Looking around is safe. The lights come back with a clap and she carries on.
Other enemies caught in her blackout are frozen too, so standing still is genuinely safe.

## Layout

- `src/` — the BepInEx plugin (REPOLib enemy built on the game's Robe prefab; host-run state machine, per-client movement watch, blackout effects).
- `package/` — Thunderstore manifest, icon and sounds (ogg).
- `sprites/`, `sprites_x4/` — her directional sprites from the Project Moon wiki, and 4x upscales made with Real-ESRGAN (anime model).
- `tools/build_model.py` — builds her mesh, rig and baked texture atlas from the sprites (`model/sedimented_model.json`, `model/sedimented_atlas.png`).
- `tools/unity_build.ps1` + `unity/SedimentedImporter.cs` — headless Unity 6000.3 (the game's version) turns that into a skinned prefab and the `sedimented` asset bundle.
- `model/bundle/sedimented` — the shipped bundle.
- `model/sedimented.glb` — the same model as a standard glTF (rig, atlas, normal map), from `tools/export_glb.py`; what every tool outside Unity works with (the Ping Viewer, Blender, ...).

## Building

```
python tools/build_model.py
powershell -File tools/unity_build.ps1     # needs Unity 6000.3 and the SedimentedModel project
python tools/export_glb.py                 # model/sedimented.glb for viewers and other tools
dotnet build -c Release                    # installs into the r2modman profile next to this folder
```

Requires BepInEx 5 and REPOLib.
